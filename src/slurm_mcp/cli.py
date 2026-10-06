"""Command line entry point: profile management, credential entry, connectivity test, ad-hoc exec, serve."""
from __future__ import annotations

import argparse
import asyncio
import getpass
import json
import os
import re
import shlex
import shutil
import sys
from pathlib import Path

from . import credentials
from .config import (AUTH_METHODS, CONFIG_PATH, SCHEDULERS, ClusterProfile, get_profile, load_profiles,
                     save_profiles)


def _int_list(text: str) -> list[int]:
    """``"0,3"`` -> ``[0, 3]`` for the device-index options."""
    try:
        return sorted({int(p) for p in str(text).replace(" ", "").split(",") if p})
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected comma-separated device indices, got {text!r}") from None


def _check_remote_path(value: str | None, option: str) -> None:
    """Catch Git Bash path conversion before it lands in the config file.

    MSYS rewrites an absolute POSIX argument into a Windows path, so ``--remote-root /home/me/work`` typed in Git
    Bash arrives as ``C:/Program Files/Git/home/me/work`` and every remote path derived from it is nonsense. The
    mangling is unmistakable, so refuse it with the two ways out instead of saving it.
    """
    if not value:
        return
    if re.match(r"^[A-Za-z]:[\\/]", value) or "/Git/" in value:
        sys.exit(f"{option}={value!r} looks like a Windows path: Git Bash rewrote an absolute POSIX path.\n"
                 f"Run it as  MSYS_NO_PATHCONV=1 slurm-mcp ... {option} /your/remote/path\n"
                 f"or use PowerShell, where no such conversion happens.")


def _split_command(text: str) -> list[str]:
    """Split ``--proxy-command`` the way a shell would.

    On Windows a backslash is a path separator, not an escape, so the split is the non-POSIX one there and the
    quotes it leaves on a token are stripped by hand: ``"C:\\Program Files\\x\\gcloud.cmd" compute ...``.
    """
    if os.name != "nt":
        return shlex.split(text)
    out: list[str] = []
    for tok in shlex.split(text, posix=False):
        if len(tok) >= 2 and tok[0] == tok[-1] and tok[0] in "\"'":
            tok = tok[1:-1]
        out.append(tok)
    return out


def find_gcloud() -> str | None:
    """The gcloud launcher: PATH first, then the Cloud SDK's default install folders on Windows."""
    found = shutil.which("gcloud")
    if found:
        return found
    if os.name == "nt":
        for base in (os.environ.get("LOCALAPPDATA"), os.environ.get("ProgramFiles(x86)"),
                     os.environ.get("ProgramFiles")):
            cand = Path(base) / "Google" / "Cloud SDK" / "google-cloud-sdk" / "bin" / "gcloud.cmd" if base else None
            if cand and cand.exists():
                return str(cand)
    return None


def iap_proxy_command(gcloud: str, project: str, zone: str) -> list[str]:
    """The Identity-Aware Proxy tunnel Google documents as an SSH ``ProxyCommand`` for VMs with no public SSH
    (CMU Orchard is one): ``gcloud compute start-iap-tunnel <host> <port> --listen-on-stdin``."""
    return [gcloud, "compute", "start-iap-tunnel", "%h", "%p", "--listen-on-stdin", "--zone", zone,
            "--project", project]


def _proxy_command_from_args(a) -> list[str] | None:
    """``--proxy-command`` verbatim, or the gcloud IAP tunnel composed from ``--iap-tunnel``."""
    proxy = _split_command(a.proxy_command) if getattr(a, "proxy_command", None) else None
    if not getattr(a, "iap_tunnel", False):
        return proxy
    if proxy:
        sys.exit("--iap-tunnel composes the proxy command itself; drop --proxy-command")
    if not (a.gcloud_project and a.gcloud_zone):
        sys.exit("--iap-tunnel needs --gcloud-project and --gcloud-zone (the VM's project and zone)")
    gcloud = a.gcloud or find_gcloud()
    if not gcloud:
        sys.exit("gcloud not found on PATH or in the Cloud SDK's default folder: install the Google Cloud CLI "
                 "(https://cloud.google.com/sdk/docs/install-sdk) or pass --gcloud PATH")
    if a.auth == "password" and not a.key:
        key = Path.home() / ".ssh" / "google_compute_engine"
        if key.exists():
            a.auth, a.key = "key", str(key)
            print(f"auth=key with the key gcloud generated: {key}")
        else:
            print(f"note: {key} does not exist yet; run 'gcloud compute ssh {a.host} --tunnel-through-iap "
                  f"--zone {a.gcloud_zone} --project {a.gcloud_project}' once to create and register it, "
                  f"or pass --auth key --key PATH")
    return iap_proxy_command(gcloud, a.gcloud_project, a.gcloud_zone)


def _cmd_cluster_add(a):
    profiles = load_profiles()
    if a.name in profiles and not a.force:
        sys.exit(f"cluster {a.name!r} already exists (use --force to overwrite)")
    _check_remote_path(a.remote_root, "--remote-root")
    _check_remote_path(getattr(a, "control_root", None), "--control-root")
    scheduler = getattr(a, "scheduler", "slurm")
    proxy = _proxy_command_from_args(a)
    p = ClusterProfile(name=a.name, host=a.host, user=a.user, port=a.port, auth=a.auth,
                       key_path=a.key, data_host=a.data_host, remote_root=a.remote_root,
                       default_account=a.account, default_partition=a.partition, scheduler=scheduler,
                       gpus_exclude=list(getattr(a, "gpus_exclude", None) or []),
                       max_gpus=getattr(a, "max_gpus", None), proxy_command=proxy,
                       control_root=getattr(a, "control_root", None), quota_limits=_quota_limits_from_args(a),
                       notes=list(getattr(a, "note", None) or []))
    try:
        p.validate()
    except ValueError as e:
        sys.exit(f"invalid profile: {e}")
    profiles[a.name] = p
    save_profiles(profiles)
    kind = "machine (no scheduler)" if scheduler == "none" else "cluster"
    print(f"saved {kind} {a.name!r} -> {CONFIG_PATH}")
    if proxy:
        print(f"  reached through: {' '.join(proxy)}")
    if p.auth == "password" and not credentials.has_password(p):
        print(f"next: slurm-mcp auth set {a.name}")


def _quota_limits_from_args(a) -> dict[str, float]:
    """``--quota-limit PATH=GB`` (repeatable) -> ``{path: GB}``; ``$HOME``/``~`` are expanded on the cluster."""
    out: dict[str, float] = {}
    for item in getattr(a, "quota_limit", None) or []:
        path, sep, gb = str(item).rpartition("=")
        if not sep or not path.strip():
            sys.exit(f"--quota-limit expects PATH=GB (e.g. '$HOME=25'), got {item!r}")
        try:
            out[path.strip()] = float(gb)
        except ValueError:
            sys.exit(f"--quota-limit {item!r}: {gb!r} is not a number of GB")
    return out


def _add_storage_args(p: argparse.ArgumentParser) -> None:
    """Where control files go, the quotas df cannot see, and standing notes about the storage."""
    p.add_argument("--control-root", help="where slurm-mcp keeps its control files (default <remote-root>/.slurm-mcp "
                                          "or $HOME/.slurm-mcp); put it on a filesystem that is not purged")
    p.add_argument("--quota-limit", action="append", metavar="PATH=GB",
                   help="a per-user quota df cannot see because it reports the whole volume, e.g. '$HOME=25'; "
                        "usage is measured with du (repeatable)")
    p.add_argument("--note", action="append", metavar="TEXT",
                   help="a standing note repeated in clusters(), e.g. '/project/community is wiped every two "
                        "weeks' (repeatable)")


def _add_proxy_args(p: argparse.ArgumentParser) -> None:
    """Hosts with no public SSH: an OpenSSH-style proxy command, or the gcloud IAP tunnel composed for you."""
    p.add_argument("--proxy-command", metavar="CMD",
                   help="reach the host through a stdin/stdout proxy (OpenSSH ProxyCommand; %%h and %%p expand "
                        "to the host and port)")
    p.add_argument("--iap-tunnel", action="store_true",
                   help="the host is a Google Cloud VM behind Identity-Aware Proxy: compose the gcloud tunnel "
                        "(needs --gcloud-project and --gcloud-zone; uses ~/.ssh/google_compute_engine)")
    p.add_argument("--gcloud-project", help="with --iap-tunnel: the VM's project (e.g. cmu-gpu-cloud)")
    p.add_argument("--gcloud-zone", help="with --iap-tunnel: the VM's zone (e.g. us-central1-c)")
    p.add_argument("--gcloud", metavar="PATH", help="with --iap-tunnel: the gcloud launcher when not on PATH")


def _cmd_host_add(a):
    """``host add`` is ``cluster add --scheduler none``: a plain SSH machine, no queue."""
    a.scheduler = "none"
    a.account = None
    a.partition = None
    _cmd_cluster_add(a)


def _cmd_cluster_list(a):
    profiles = load_profiles()
    if not profiles:
        print("nothing configured yet:")
        print("  a SLURM cluster: slurm-mcp cluster add NAME --host H --user U")
        print("  a plain machine: slurm-mcp host add NAME --host H --user U")
        return
    for name, p in sorted(profiles.items()):
        if p.auth == "password":
            cred = "password stored" if credentials.has_password(p) else "NO PASSWORD STORED"
        else:
            cred = p.auth
        extra = f"  data_host={p.data_host}" if p.data_host else ""
        if p.proxy_command:
            extra += f"  proxy={Path(p.proxy_command[0]).name}"
        if p.scheduler == "none":
            extra += "  scheduler=none"
            if p.gpus_exclude:
                extra += f" gpus_exclude={','.join(str(i) for i in p.gpus_exclude)}"
            if p.max_gpus is not None:
                extra += f" max_gpus={p.max_gpus}"
        print(f"{name:12s} {p.user}@{p.host}:{p.port}  auth={p.auth} [{cred}]{extra}")


def _cmd_cluster_remove(a):
    profiles = load_profiles()
    p = profiles.pop(a.name, None)
    if p is None:
        sys.exit(f"unknown cluster {a.name!r}")
    save_profiles(profiles)
    if p.auth == "password":
        credentials.delete_password(p)
    print(f"removed {a.name!r}")


def _cmd_auth_set(a):
    p = get_profile(a.name)
    if not sys.stdin.isatty():
        sys.exit("refusing to read a password from a non-interactive stdin; run this in your own terminal")
    pw = getpass.getpass(f"Password for {p.credential_id}: ")
    if not pw:
        sys.exit("empty password; nothing stored")
    credentials.set_password(p, pw)
    print(f"stored in {credentials.backend_name()} under service 'slurm-mcp', id '{p.credential_id}'")


def _cmd_auth_clear(a):
    p = get_profile(a.name)
    print("cleared" if credentials.delete_password(p) else "nothing stored")


def _cmd_auth_status(a):
    print(f"keyring backend: {credentials.backend_name()}")
    for name, p in sorted(load_profiles().items()):
        if p.auth == "password":
            print(f"{name:12s} {'stored' if credentials.has_password(p) else 'MISSING'}")


async def _test(name: str) -> int:
    """Connect and report what the far end is. A machine is asked about its GPUs, a cluster about SLURM."""
    from .config import is_host
    from .transport import SSHTransport

    p = get_profile(name)
    probe = ("echo OK; hostname -f; whoami; nvidia-smi --query-gpu=index,name,memory.used,memory.total "
             "--format=csv,noheader 2>/dev/null || echo 'no nvidia-smi'") if is_host(p) else \
            "echo OK; hostname -f; whoami; sinfo --version"
    async with SSHTransport(p) as t:
        r = await t.run(probe, timeout=60)
        print(r.stdout.strip())
        if r.stderr.strip():
            print(r.stderr.strip(), file=sys.stderr)
        return r.returncode


def _cmd_test(a):
    sys.exit(asyncio.run(_test(a.name)))


async def _exec(name: str, cmd: str, timeout: float, as_json: bool) -> int:
    from .transport import SSHTransport

    p = get_profile(name)
    async with SSHTransport(p) as t:
        r = await t.run(cmd, timeout=timeout)
        if as_json:
            print(json.dumps({"rc": r.returncode, "stdout": r.stdout, "stderr": r.stderr,
                              "seconds": r.seconds}))
        else:
            sys.stdout.write(r.stdout)
            if r.stderr:
                sys.stderr.write(r.stderr)
        return r.returncode


def _cmd_exec(a):
    cmd = " ".join(shlex.quote(c) for c in a.cmd) if a.quote else " ".join(a.cmd)
    sys.exit(asyncio.run(_exec(a.name, cmd, a.timeout, a.json)))


def _cmd_serve(a):
    from .server import main as serve_main  # lazy: server imports mcp

    argv = []
    if a.fake:
        argv.append("--fake")       # phase 3: in-process fake cluster; a documented no-op placeholder today
    if a.debug:
        argv.append("--debug")
    serve_main(argv)


def _open_store():
    """The ledger the running server uses (``~/.slurm-mcp/state.db``); imported late to keep startup cheap."""
    from .server import state_db_path
    from .store import Store

    return Store(state_db_path())


def _cmd_monitor_status(a):
    """Who owns the Monitor lease, and how long ago they said so."""
    import time

    store = _open_store()
    try:
        row = store.read_sync(lambda c: store.lease_get(c))
        if row is None:
            print("no monitor lease: no slurm-mcp server is running against this ledger")
            return
        age = time.time() - float(row["renewed_local"])
        alive = store._holder_alive(row)
        liveness = {True: "alive", False: "DEAD", None: "on another host, cannot be checked"}[alive]
        print(f"lease held by pid {row['owner_pid']} on {row['owner_host']} (token {row['token']}), "
              f"renewed {age:.0f}s ago, holder {liveness}")
        if alive is False or age > 300:
            print("that holder is not monitoring anything; take it with: slurm-mcp monitor takeover --force")
    finally:
        store.close()


def _cmd_monitor_takeover(a):
    """Take the Monitor lease from a holder this process cannot prove is gone (design section 5.8, humans only)."""
    store = _open_store()
    try:
        before = store.read_sync(lambda c: store.lease_get(c))
        info = store.write_sync(lambda c: store.lease_acquire(c, force=a.force))
        if not info.acquired:
            held_by = before["owner_pid"] if before else "?"
            sys.exit(f"lease still held by pid {held_by} ({info.reason}); "
                     f"stop that process, or repeat with --force to take it anyway")
        print(f"lease taken (token {info.token}, {info.reason}); the holder's next write fails with LeaseLost")
        print("restart the slurm-mcp server so its Monitor starts on the new token")
    finally:
        store.close()


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="slurm-mcp", description="SLURM-over-SSH MCP server and helper CLI")
    sub = ap.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("cluster", help="manage cluster profiles").add_subparsers(dest="sub", required=True)
    add = c.add_parser("add")
    add.add_argument("name")
    add.add_argument("--host", required=True)
    add.add_argument("--user", required=True)
    add.add_argument("--port", type=int, default=22)
    add.add_argument("--auth", choices=AUTH_METHODS, default="password")
    add.add_argument("--key", help="private key path (auth=key)")
    add.add_argument("--data-host", help="dedicated data transfer node hostname")
    add.add_argument("--remote-root", help="default remote directory for uploaded work")
    add.add_argument("--account", help="default SLURM account (-A)")
    add.add_argument("--partition", help="default SLURM partition (-p)")
    add.add_argument("--scheduler", choices=SCHEDULERS, default="slurm",
                     help="'none' for a plain SSH machine with no queue (same as 'slurm-mcp host add')")
    add.add_argument("--gpus-exclude", type=_int_list, default=None, metavar="0,3",
                     help="scheduler=none: device indices slurm-mcp never picks (e.g. a display GPU)")
    _add_proxy_args(add)
    _add_storage_args(add)
    add.add_argument("--max-gpus", type=int, default=None,
                     help="scheduler=none: never hold more than this many of the machine's GPUs at once")
    add.add_argument("--force", action="store_true")
    add.set_defaults(fn=_cmd_cluster_add)
    c.add_parser("list").set_defaults(fn=_cmd_cluster_list)
    rm = c.add_parser("remove")
    rm.add_argument("name")
    rm.set_defaults(fn=_cmd_cluster_remove)

    h = sub.add_parser("host", help="manage plain SSH machines (no scheduler)").add_subparsers(dest="sub",
                                                                                              required=True)
    hadd = h.add_parser("add", help="add a machine: slurm-mcp host add drc --host drc.example.edu --user me")
    hadd.add_argument("name")
    hadd.add_argument("--host", required=True)
    hadd.add_argument("--user", required=True)
    hadd.add_argument("--port", type=int, default=22)
    hadd.add_argument("--auth", choices=AUTH_METHODS, default="password")
    hadd.add_argument("--key", help="private key path (auth=key)")
    hadd.add_argument("--data-host", help="dedicated data transfer host, when the machine has one")
    hadd.add_argument("--remote-root", help="where work goes on the machine (default $HOME)")
    hadd.add_argument("--gpus-exclude", type=_int_list, default=None, metavar="0,3",
                      help="device indices slurm-mcp never picks (e.g. the one driving a display)")
    _add_proxy_args(hadd)
    _add_storage_args(hadd)
    hadd.add_argument("--max-gpus", type=int, default=None,
                      help="never hold more than this many of the machine's GPUs at once")
    hadd.add_argument("--force", action="store_true")
    hadd.set_defaults(fn=_cmd_host_add)
    h.add_parser("list", help="same as 'cluster list'").set_defaults(fn=_cmd_cluster_list)
    hrm = h.add_parser("remove")
    hrm.add_argument("name")
    hrm.set_defaults(fn=_cmd_cluster_remove)

    au = sub.add_parser("auth", help="store / clear passwords in the OS keyring")
    au = au.add_subparsers(dest="sub", required=True)
    s = au.add_parser("set", help="prompt for a password at the terminal and store it")
    s.add_argument("name")
    s.set_defaults(fn=_cmd_auth_set)
    cl = au.add_parser("clear")
    cl.add_argument("name")
    cl.set_defaults(fn=_cmd_auth_clear)
    au.add_parser("status").set_defaults(fn=_cmd_auth_status)

    t = sub.add_parser("test", help="connect and run a trivial command")
    t.add_argument("name")
    t.set_defaults(fn=_cmd_test)

    e = sub.add_parser("exec", help="run a shell command on a cluster: slurm-mcp exec NAME -- CMD...")
    e.add_argument("name")
    e.add_argument("--timeout", type=float, default=120)
    e.add_argument("--json", action="store_true")
    e.add_argument("--quote", action="store_true", help="shell-quote each argument instead of joining raw")
    e.add_argument("cmd", nargs=argparse.REMAINDER)
    e.set_defaults(fn=_cmd_exec)

    m = sub.add_parser("monitor", help="inspect or take the Monitor lease").add_subparsers(dest="sub", required=True)
    m.add_parser("status", help="who owns the Monitor lease").set_defaults(fn=_cmd_monitor_status)
    to = m.add_parser("takeover", help="take the lease from a holder that is gone (--force even if it is alive)")
    to.add_argument("--force", action="store_true",
                    help="take the lease even from a live holder; that process stops monitoring on its next write")
    to.set_defaults(fn=_cmd_monitor_takeover)

    sv = sub.add_parser("serve", help="run the MCP server on stdio")
    sv.add_argument("--fake", action="store_true",
                    help="serve the in-process fake cluster for manual Claude Code sessions (phase 3; no-op today)")
    sv.add_argument("--debug", action="store_true", help="verbose logging to stderr")
    sv.set_defaults(fn=_cmd_serve)
    return ap


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    if getattr(args, "cmd", None) == "exec" and args.cmd and args.cmd[0] == "--":
        args.cmd = args.cmd[1:]
    args.fn(args)


if __name__ == "__main__":
    main()
