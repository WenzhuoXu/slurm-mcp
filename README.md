# slurm-mcp

Talk to your compute in English from a Claude Code session. Provision it, submit jobs, balance them across
partitions and clusters by wait time and cost, get told when they finish or fail, and pull the results back —
over nothing but the SSH login you already have.

It is general to any SSH-reachable SLURM cluster: give it a hostname, a username and a password and it
discovers partitions, QOS, accounts, charging, quotas and preemption policy for itself.

It also drives machines that have **no scheduler at all** — a lab GPU box, a workstation, a cloud VM. Those get
the same tools, the same ledger and the same "tell me when it's done": what a cluster gets from SLURM, such
machines get from slurm-mcp itself, including picking GPUs nobody else is using.

![what it replaces](docs/img/01-what-it-replaces.svg)

Verified against **CMU TRACE** and **PSC Bridges-2** (both SLURM 22.05.11): connection, discovery, quota and
placement on both; the full submit → monitor → logs → collect loop and held allocations on TRACE. Every
number in the figures is from a recorded run on 2026-09-02. **CMU Orchard** (SLURM 26.05.2, reachable only
through a Google Cloud IAP tunnel) joined on 2026-10-06: connection through the tunnel, discovery, status,
placement, files and commands, with its command outputs captured as fixtures. No job has run there yet: the
queue was days deep that afternoon.

The no-scheduler path is verified the same way, plus end to end on a real lab machine (**CMU DRC**, 4 × RTX 4000
Ada, Ubuntu 22.04, no scheduler, shared with other users): discovery, per-device occupancy, a 1-GPU job from
`submit_job` to `COMPLETED` with `CUDA_VISIBLE_DEVICES` pinned and the payload seeing exactly that device, logs,
`collect_results`, a held allocation with commands on it, release, and nothing of ours left running. It found
three bugs the in-process fake could not — see `docs/clusters.md` — and fixtures captured from it now pin the
parsers.

---

## What you can ask for

You never name a tool. You say what you want; Claude picks from the twenty.

![the twenty tools, grouped by intent](docs/img/05-capabilities.svg)

---

## Setting it up

```
git clone https://github.com/WenzhuoXu/slurm-mcp.git
cd slurm-mcp
uv venv .venv
uv pip install --python .venv/Scripts/python.exe -e ".[dev]"
```

Add a cluster and store its password. **PowerShell** (the recommended shell on Windows — it needs the leading
`.\`, or the command is read as a cmdlet name and you get *"is not recognized as the name of a cmdlet"*):

```powershell
.\.venv\Scripts\slurm-mcp.exe cluster add mycluster --host login.example.edu --user me
.\.venv\Scripts\slurm-mcp.exe auth set mycluster
.\.venv\Scripts\slurm-mcp.exe test mycluster
```

Or add a machine with no scheduler — a lab GPU box:

```powershell
.\.venv\Scripts\slurm-mcp.exe host add drc --host drc.lan.local.cmu.edu --user wxu
.\.venv\Scripts\slurm-mcp.exe auth set drc
.\.venv\Scripts\slurm-mcp.exe test drc
```

The same in **Git Bash** (no `.\`, but prefix `MSYS_NO_PATHCONV=1` whenever an argument is an absolute remote
path such as `--remote-root /home/wxu/work`, or MSYS rewrites it into a Windows path) or on **macOS/Linux**
(`.venv/bin/slurm-mcp`):

```bash
.venv/Scripts/slurm-mcp host add drc --host drc.lan.local.cmu.edu --user wxu
.venv/Scripts/slurm-mcp auth set drc
```

Or a cluster whose login node has **no public SSH**. CMU **Orchard** sits behind Google Cloud's Identity-Aware
Proxy, so every connection runs through a `gcloud` tunnel. Install the Google Cloud CLI, run `gcloud auth login`
and one `gcloud compute ssh orchard-login-001 --tunnel-through-iap --zone us-central1-c --project cmu-gpu-cloud`
in your own terminal (that creates and registers `~/.ssh/google_compute_engine`), then:

```powershell
.\.venv\Scripts\slurm-mcp.exe cluster add orchard --host orchard-login-001 --user <andrew-id> --account ccm --iap-tunnel --gcloud-project cmu-gpu-cloud --gcloud-zone us-central1-c --remote-root /project/community/<andrew-id> --control-root '$HOME/.slurm-mcp' --quota-limit '$HOME=25' --note '/project/community is wiped every two weeks: collect results promptly'
.\.venv\Scripts\slurm-mcp.exe test orchard
```

`--iap-tunnel` composes the tunnel command (`gcloud compute start-iap-tunnel %h %p --listen-on-stdin ...`),
finds `gcloud` on PATH or in the Cloud SDK's default folder, and uses the key gcloud generated, so there is no
password to store. Any other OpenSSH-style proxy works too: `--proxy-command "ssh -W %h:%p jump.example.org"`.
The proxy's stderr never touches the SSH stream (a chatty `gcloud` would otherwise corrupt the session) and is
quoted back when a connect fails, so an expired Google session reads "run 'gcloud auth login'", not "unreachable".

The storage flags matter on every cluster whose home is a **25 GB hard quota inside a multi-terabyte share**
(Orchard, TRACE): `df` reports the share, so `--quota-limit '$HOME=25'` makes slurm-mcp measure your home with
`du` and refuse an upload that would not fit, `--remote-root` keeps work off it, `--control-root` keeps the
control files on a filesystem that is not purged, and `--note` repeats a standing warning in `clusters()`.

`auth set` prompts at your own terminal and stores the password in the OS keyring. It refuses to read from a
pipe, so nothing else can feed it one, and the password never reaches a config file, a log or a command line.
Useful extras on `cluster add`: `--data-host` (a dedicated transfer node), `--remote-root` (where work goes),
`--control-root` (where the control files go), `--quota-limit '$HOME=25'` (a per-user quota `df` cannot see),
`--note` (a standing warning repeated in `clusters()`), `--account`, `--partition`. On `host add`: `--gpus-exclude 3` (never touch device 3 — the one driving a display)
and `--max-gpus 2` (never hold more than two of the machine's GPUs at once, because other people use it too).

`cluster add`/`host add` refuse a `--remote-root` that Git Bash mangled into `C:/Program Files/Git/...` rather
than saving it, and name the two ways out.

Register the server with Claude Code:

```
claude mcp add slurm --scope user -- /path/to/slurm-mcp/.venv/Scripts/python.exe -m slurm_mcp.server
```

Use `claude mcp add`, **not** `claude_desktop_config.json`. Servers listed there are proxied by the desktop
app's MCP bridge, which applies a fixed four-minute timeout, sends no progress token and drops late results.
The CLI client has none of those limits and moves long calls to the background instead.

To stop the read-only tools prompting, add them to `permissions.allow`: `mcp__slurm__clusters`,
`mcp__slurm__cluster_status`, `mcp__slurm__list_jobs`, `mcp__slurm__job_status`, `mcp__slurm__job_logs`,
`mcp__slurm__remote_ls`, `mcp__slurm__remote_read`, `mcp__slurm__wait_for_events`, `mcp__slurm__plan_job`.

---

## A machine with no scheduler

A lab GPU box is not a cluster: there is no queue to wait in, nothing charges you, and nothing stops a colleague
from starting a run on the GPU you were about to use. So `scheduler=none` hosts keep everything that is really
about SSH — files, transfers, the ledger, events, notifications — and slurm-mcp supplies what SLURM would have:

```
"what's free on drc?"          -> cluster_status('drc')        4 GPUs, 2 free; 1 and 2 are chaneuis's python (17 GB)
"train on drc, 1 GPU, 8h"      -> submit_job(...)              picks a free device, pins CUDA_VISIBLE_DEVICES, runs now
"tell me when it's done"       -> wait_for_events(...)          completed / failed / timeout, with the exit code
"hold a GPU while I poke"      -> allocate(...) + alloc_run     a device reserved, commands fired at it
```

- **GPUs are chosen, not assumed.** A device counts as busy when another user's process is on it, when memory or
  utilisation says something invisible is using it, or when another slurm-mcp job holds it. A refusal names the
  occupant. Ask for more GPUs than are *free* and the job waits **in the ledger**, then starts by itself when
  devices free up — no queue required. Ask for more than the machine *has* (or than `--max-gpus` allows) and it
  fails immediately instead of waiting for something that can never happen.
- **Jobs survive your laptop.** The payload is started detached through the same `wrap.sh` a cluster job uses, so
  exit codes, timeouts, cancels, logs, heartbeats and `collect_results` work identically. `slurm_id` is a pid.
- **The time limit is real.** Nothing on the machine enforces `time`, so the job's own wrapper is signalled at
  the limit exactly as SLURM would, and the result is reported `TIMEOUT`, not `FAILED`.
- **Etiquette is configurable**: `--gpus-exclude` for a display GPU, `--max-gpus` for how much of a shared box
  slurm-mcp may hold.

What such a machine cannot do, and says so instead of guessing: `plan_job` (nothing to rank without a queue),
automatic placement across hosts (a machine is never an auto candidate — name it), `rebalance`, `hold`/`requeue`,
job arrays and dependencies. Full contract in `docs/design.md` §14.

---

## How it decides where to run

`plan_job` ranks every partition you are entitled to use across every cluster you configured, takes a real
`sbatch --test-only` start estimate for the best few, prices a run in SUs, and explains each score. Nothing is
submitted and nothing is charged.

![the placement decision](docs/img/02-placement.svg)

Tune it with `configure(placement={...})`:

| knob | effect |
|---|---|
| `objective` | `balanced` (default, 0.25 h per SU), `fastest` (0.02), `cheapest` (2.0) |
| `su_reserve` | SUs never spent by automatic placement (default 50) |
| `max_running_per_target` | etiquette cap, e.g. `{"trace:biosimmlab*": 1}` |
| `targets_allow` / `targets_deny` | globs on target keys |
| `prefer_cluster` | tie-break toward one cluster |
| `rebalance.min_gain_h` | how much sooner a move must start before it happens |

A job asking for no GPUs is never auto-placed on a GPU partition. Name the partition explicitly if you want
one.

---

## What happens while you are away

![the job lifecycle](docs/img/03-lifecycle.svg)

`wait_for_events` blocks for as long as you like. Claude Code moves it to the background after two minutes and
returns the result as a notification, so *"tell me when it's done"* is a thing you can actually say. Events
are only consumed when you acknowledge them, so an answer that arrives while your laptop is shut is replayed
rather than lost.

Windows toasts reach you directly; `configure(notify={...})` adds a webhook or turns on SLURM mail.

---

## What actually runs where

![architecture](docs/img/04-architecture.svg)

---

## Holding a node

For a series of short commands, queueing each one is the wrong shape. `allocate` reserves a node and parks an
agent on it; `alloc_run` fires commands at that node — not at the login node — each with its own id, exit code
and saved output. `idle_release_min` makes the allocation end itself so it stops charging if you wander off.

Because the agent reads a file queue rather than holding an `srun` channel, commands survive a dropped
connection, a server restart and a sleeping laptop.

<details>
<summary>What a tool result actually looks like</summary>

Every tool returns a one-line `summary`, a `next` suggestion and the structured detail. This is the real
result of `alloc_run` against TRACE:

```json
{
  "summary": "a10.c1 finished rc=0 in 5s",
  "next": null,
  "cmd_id": "a10.c1",
  "alloc_id": "a10",
  "state": "done",
  "rc": 0,
  "out_tail": "trace123.wec.local.cmu.edu\n4\n              total        used        free\nMem:            755           3         545",
  "seconds": 4.5,
  "out_path": "/trace/group/biosimmlab/wxu2/.slurm-mcp/jobs/a10/a1/cmds/001.out"
}
```

</details>

---

## Troubleshooting

| symptom | cause and fix |
|---|---|
| `E_AUTH` | no password stored, or it changed. `slurm-mcp auth set <cluster>` in your own terminal |
| `E_UNREACHABLE` on TRACE | off campus without the VPN. Connect Cisco Secure Client to `vpn.cmu.edu` |
| `E_UNREACHABLE` on Orchard | the Google session expired: the message quotes gcloud. `gcloud auth login` in your own terminal, then `clusters(refresh=True)` |
| `E_HOSTKEY` | the host key changed for an address seen before. Confirm with the site, then `slurm-mcp hostkeys forget <cluster>` |
| `E_QUOTA` | the destination is full. The message names the free space and your five largest files |
| `E_QOS` on Bridges-2 | that partition needs an explicit QOS; the server picks one, but `RM*` needs `--qos=low` without an RM allocation |
| `E_SCRIPT` | a `script` must begin with `#!`; use `command` for a one-liner |
| `E_ALLOC_NOT_READY` | the allocation is still queued. Wait for the `alloc_ready` event |
| SFTP refused on a login node | expected on Bridges-2. File work is routed to `data.bridges2.psc.edu` automatically |
| a job is stuck `SUBMITTING` | the reply to `sbatch` was lost. The monitor confirms it from the job comment; never resubmit by hand |
| `E_NO_SCHEDULER` | you asked a plain machine for something only a queue can do. The message names what to use instead |
| `E_NO_GPU_FREE` / a job sitting in `QUEUED` on a machine | every device is in use. `cluster_status('<machine>', detail='gpus')` says by whom; the job starts itself when one frees |
| a job on a machine ends `LOST` | its process vanished without writing an exit status — a reboot, or a `kill -9`. `job_logs` still has the output up to that point |

---

## Layout

`src/slurm_mcp/` holds the server: `transport.py` (asyncssh), `slurm/` (command builders, parsers,
discovery), `host/` (the same three for machines with no scheduler, plus GPU arbitration), `store.py` (SQLite
ledger), `monitor.py` (reconciliation), `submitter.py`, `placer.py`, `transfer.py`, `alloc.py`, `tools/` (the
twenty tools) and `helpers/` (the four scripts that run on the far end). `docs/design.md` is the full contract
(§14 is the host path); `docs/clusters.md` records what the real clusters and the lab machine actually do.

Tests: `.venv/Scripts/pytest -q tests`. A fake SLURM under `tests/fakeslurm/` replays recorded output from
both real clusters, so the parsers are tested against what those sites actually print rather than against
invented text. `tests/fakehost/` does the same for a machine — a stub `nvidia-smi` you can make busy or break,
served over an in-process SSH server **with no SLURM on its PATH**, so any code path that reaches for `sbatch`
on a plain machine fails the test.

The figures are generated, not drawn by hand — `docs/img/` is built from recorded runs.
