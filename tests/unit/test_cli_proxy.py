"""``cluster add --iap-tunnel`` / ``--proxy-command``: hosts with no public SSH (design section 2.1).

CMU Orchard's login node is only reachable through a gcloud Identity-Aware Proxy tunnel. ``--iap-tunnel``
composes that ProxyCommand and picks the key gcloud generated; ``--proxy-command`` stores any other proxy
verbatim. These tests pin what lands in config.json, since the transport expands it as-is.
"""
from __future__ import annotations

import json
import os

import pytest

from slurm_mcp import cli, config


@pytest.fixture
def home(tmp_path, monkeypatch):
    """An isolated config file and no keyring lookups."""
    monkeypatch.setattr(config, "CONFIG_DIR", tmp_path)
    monkeypatch.setattr(config, "CONFIG_PATH", tmp_path / "config.json")
    monkeypatch.setattr(config, "KNOWN_HOSTS_PATH", tmp_path / "known_hosts")
    monkeypatch.setattr(cli, "CONFIG_PATH", tmp_path / "config.json")
    monkeypatch.setattr(cli.credentials, "has_password", lambda p: False)
    return tmp_path


def _saved(home, name: str) -> dict:
    return json.loads((home / "config.json").read_text(encoding="utf-8"))["clusters"][name]


IAP = ["--iap-tunnel", "--gcloud-project", "cmu-gpu-cloud", "--gcloud-zone", "us-central1-c"]


def test_iap_tunnel_composes_gcloud_and_picks_its_key(home, tmp_path, monkeypatch, capsys):
    ssh_home = tmp_path / "sshhome"
    key = ssh_home / ".ssh" / "google_compute_engine"
    key.parent.mkdir(parents=True)
    key.write_text("private")
    monkeypatch.setattr(cli.Path, "home", classmethod(lambda cls: ssh_home))
    gcloud = tmp_path / "gcloud.cmd"
    gcloud.write_text("")
    cli.main(["cluster", "add", "orchard", "--host", "orchard-login-001", "--user", "wxu2", "--account", "ccm",
              *IAP, "--gcloud", str(gcloud)])
    d = _saved(home, "orchard")
    assert d["proxy_command"] == [str(gcloud), "compute", "start-iap-tunnel", "%h", "%p", "--listen-on-stdin",
                                  "--zone", "us-central1-c", "--project", "cmu-gpu-cloud"]
    assert d["auth"] == "key" and d["key_path"] == str(key) and d["default_account"] == "ccm"
    out = capsys.readouterr().out
    assert "google_compute_engine" in out and "reached through" in out and "auth set" not in out


def test_iap_tunnel_without_the_gcloud_key_keeps_password_auth_and_says_what_to_run(home, tmp_path, monkeypatch,
                                                                                    capsys):
    monkeypatch.setattr(cli.Path, "home", classmethod(lambda cls: tmp_path / "nokeys"))
    gcloud = tmp_path / "gcloud.cmd"
    gcloud.write_text("")
    cli.main(["cluster", "add", "orchard", "--host", "orchard-login-001", "--user", "wxu2", *IAP, "--gcloud",
              str(gcloud)])
    assert _saved(home, "orchard")["auth"] == "password"
    assert "gcloud compute ssh orchard-login-001 --tunnel-through-iap" in capsys.readouterr().out


def test_iap_tunnel_needs_project_and_zone(home):
    with pytest.raises(SystemExit) as ei:
        cli.main(["cluster", "add", "o", "--host", "h", "--user", "u", "--iap-tunnel", "--gcloud-project", "p"])
    assert "--gcloud-zone" in str(ei.value)


def test_iap_tunnel_without_gcloud_installed_says_so(home, monkeypatch):
    monkeypatch.setattr(cli, "find_gcloud", lambda: None)
    with pytest.raises(SystemExit) as ei:
        cli.main(["cluster", "add", "o", "--host", "h", "--user", "u", *IAP])
    assert "gcloud not found" in str(ei.value)


def test_iap_tunnel_and_proxy_command_are_exclusive(home, tmp_path):
    with pytest.raises(SystemExit) as ei:
        cli.main(["cluster", "add", "o", "--host", "h", "--user", "u", *IAP, "--proxy-command", "ssh -W %h:%p j"])
    assert "drop --proxy-command" in str(ei.value)


def test_proxy_command_is_stored_verbatim_on_hosts_too_and_listed(home, capsys):
    cli.main(["host", "add", "box", "--host", "box.internal", "--user", "me", "--proxy-command",
              "ssh -W %h:%p jump.example.org"])
    assert _saved(home, "box")["proxy_command"] == ["ssh", "-W", "%h:%p", "jump.example.org"]
    assert _saved(home, "box")["scheduler"] == "none"
    capsys.readouterr()
    cli.main(["cluster", "list"])
    assert "proxy=ssh" in capsys.readouterr().out


@pytest.mark.skipif(os.name != "nt", reason="Windows path quoting")
def test_proxy_command_keeps_windows_paths_intact(home):
    cmd = r'"C:\Program Files\Google\Cloud SDK\google-cloud-sdk\bin\gcloud.cmd" compute start-iap-tunnel %h %p'
    cli.main(["cluster", "add", "c", "--host", "h", "--user", "u", "--proxy-command", cmd])
    assert _saved(home, "c")["proxy_command"] == [
        r"C:\Program Files\Google\Cloud SDK\google-cloud-sdk\bin\gcloud.cmd", "compute", "start-iap-tunnel",
        "%h", "%p"]


def test_storage_flags_control_root_quota_limit_and_notes(home):
    cli.main(["cluster", "add", "orchard", "--host", "orchard-login-001", "--user", "wxu2",
              "--remote-root", "/project/community/wxu2", "--control-root", "$HOME/.slurm-mcp",
              "--quota-limit", "$HOME=25", "--quota-limit", "/project/flame/wxu2=100",
              "--note", "/project/community is wiped every two weeks", "--note", "/tmp only on compute nodes"])
    d = _saved(home, "orchard")
    assert d["remote_root"] == "/project/community/wxu2" and d["control_root"] == "$HOME/.slurm-mcp"
    assert d["quota_limits"] == {"$HOME": 25.0, "/project/flame/wxu2": 100.0}
    assert d["notes"] == ["/project/community is wiped every two weeks", "/tmp only on compute nodes"]
    with pytest.raises(SystemExit) as ei:
        cli.main(["cluster", "add", "x", "--host", "h", "--user", "u", "--quota-limit", "25"])
    assert "PATH=GB" in str(ei.value)
    with pytest.raises(SystemExit) as ei:
        cli.main(["cluster", "add", "x", "--host", "h", "--user", "u", "--quota-limit", "$HOME=lots"])
    assert "not a number" in str(ei.value)
    with pytest.raises(SystemExit) as ei:
        cli.main(["cluster", "add", "x", "--host", "h", "--user", "u", "--control-root", "C:/Program Files/Git/home/me"])
    assert "Git Bash" in str(ei.value)


def test_find_gcloud_prefers_path_then_the_sdk_folder(tmp_path, monkeypatch):
    monkeypatch.setattr(cli.shutil, "which", lambda name: "C:/on/path/gcloud.cmd")
    assert cli.find_gcloud() == "C:/on/path/gcloud.cmd"
    monkeypatch.setattr(cli.shutil, "which", lambda name: None)
    if os.name == "nt":
        sdk = tmp_path / "Google" / "Cloud SDK" / "google-cloud-sdk" / "bin"
        sdk.mkdir(parents=True)
        (sdk / "gcloud.cmd").write_text("")
        monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
        assert cli.find_gcloud() == str(sdk / "gcloud.cmd")
        monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "empty"))
        monkeypatch.setenv("ProgramFiles(x86)", str(tmp_path / "empty"))
        monkeypatch.setenv("ProgramFiles", str(tmp_path / "empty"))
    assert cli.find_gcloud() is None
