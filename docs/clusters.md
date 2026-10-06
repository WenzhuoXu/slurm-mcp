# Host survey (clusters 2026-09-01, the DRC lab machine 2026-09-12, Orchard 2026-10-06)

Empirical facts gathered through the slurm-mcp transport. Both clusters: SLURM 22.05.11, RHEL 8, OpenSSH 8.0,
`select/cons_tres` with `CR_CPU_MEMORY`, `AccountingStorageEnforce=associations,limits,qos,safe`,
`PriorityType=priority/multifactor` (FairShare 1e6, QOS 5e6, Age 1e4), backfill scheduler, `MaxArraySize=1001`,
`jq`, `tar`, `seff`, `sacct` (fields incl. JobIDRaw, DerivedExitCode, Reason, SubmitLine, WorkDir, Flags,
TRESUsageInTot, MaxRSS, ElapsedRaw; **no `Restarts` field** -> use `scontrol show job`). Neither accepts SSH keys
(publickey advertised, authorized_keys ignored); password auth, no 2FA.

## CMU TRACE (`trace.cmu.edu`, user wxu2)

| item | value |
|---|---|
| account / group | `biosimmlab` (gid 5017); QOS allowed: normal, batchpartition, prioritypartition, cpuonly-debug-qos |
| home | `/trace/home/wxu2` (NFS, 932 TB volume, no per-user quota shown) |
| work dir | `/trace/group/biosimmlab/wxu2/` (3 TB group volume, 76% used) |
| env vars | none of PROJECT/SCRATCH/LOCAL set |
| login node | 8 CPU / 31 GB — keep MCP-side work light |
| preemption | `PreemptType=preempt/partition_prio`, `PreemptMode=GANG,REQUEUE`; **`JobRequeue=0`** so jobs must pass `--requeue` to survive preemption; `KillWait=300s` |
| queue visibility | `MinJobAge=300s`; `bf_max_job_user=10` (only 10 pending jobs per user are considered by backfill) |
| rsync | `/usr/bin/rsync` available; `mail`/`sendmail` available |
| modules | anaconda3/2023.03-1 (user's scripts still load anaconda3/2021.05 + aocc/3.2.0 + cuda/11.7), cuda/12.8, python/3.11.2 |
| conda | `~/.conda/envs/pyg` (activated via `source ~/.bashrc; conda activate pyg`) |

Partitions (`sinfo`/`scontrol show partition`):

| partition | nodes | per node | max time | notes |
|---|---|---|---|---|
| `batch` | trace[01-29] (29) | 128c, 2 TB, **1x A40** | QoS batchpartition MaxWall **2 d** | tier 1, PreemptMode=REQUEUE (victim of priority partitions); DefMemPerCPU 8048 MB; AllowQos normal,batch |
| `biosimmlab` | same trace[01-29] | same | 2 d (QoS priorityphase1node1, prio 10000) | **tier 20 → preempts batch**; AllowGroups=biosimmlab; use for urgent work, mind lab etiquette (name suggests one node's worth) |
| `cpuonly` | trace[100-122] (23) | 96c, 773 GB, no GPU | 2 d | GANG,REQUEUE; was mostly idle at survey time |
| `cpuonly-debug` | trace123 (1) | 96c | 4 h | QoS cpu=24 |

Observed at survey: batch had 245 pending / 27 running; the user's 6 GPU jobs were top-priority (fairshare 0.25 →
priority ~251k vs next user 55k) but blocked on GPUs. `sbatch --test-only` estimates: batch 1-GPU job ~6 h wait,
biosimmlab immediate, cpuonly immediate. User job style (`jobs/train_wobl.job`):

```
#SBATCH -p batch
#SBATCH --gpus=a40
#SBATCH --ntasks-per-node=64
#SBATCH --mem=512G
#SBATCH -t 24:00:00
#SBATCH --requeue
#SBATCH -J wobl
#SBATCH -o logs/sweep/wobl_%j.out
#SBATCH -e logs/sweep/wobl_%j.err
module load aocc/3.2.0; module load cuda/11.7; module load anaconda3/2021.05
source /trace/home/wxu2/.bashrc; conda activate pyg
cd /trace/group/biosimmlab/wxu2/vascular_super_resolution
python3 run_DS_3D.py --dataset=... --exp_config=configs/sweep/runs/wobl_exp.yaml ...
```

## PSC Bridges-2 (`bridges2.psc.edu`, user wxu7; transfer node `data.bridges2.psc.edu`)

| item | value |
|---|---|
| account | `mch250030p` — **GPU-only allocation**, 482 / 3,639 SU left, ends 2026-12-08 |
| QOS allowed | `gpu`, `gpuinteract`, `low`, `push`, `unlimited`, `ft` — **no `rm`** → RM/RM-shared only via `--qos=low` (priority 0, NoReserve scavenger; started immediately in test) |
| home | `/jet/home/wxu7` — 25 GB quota, 70% used |
| project | `$PROJECT=/ocean/projects/mch250030p/wxu7` — project quota 405 GB, **95% used** (383 GB) |
| login node | 256c / 251 GB, load ~30, 87 users |
| preemption | `PreemptMode=OFF`; `JobRequeue=1`; `KillWait=400s`; `MinJobAge=200s` |
| scheduler | `bf_window=7200` (5 d), `bf_max_job_user_part=20`, `bf_resolution=3600`, `defer`, `kill_invalid_depend` |
| rsync | **not on login node** (tar only) |
| SFTP / exec (measured 2026-09-02) | **login node refuses the SFTP subsystem** (`Session request failed`) but exec channels work, incl. stdin writes (`cat > file`); **`data.bridges2.psc.edu` refuses exec** (`Login denied: <cmd> is not an allowed command`) but serves SFTP over the same `/ocean` and `/jet` filesystems |
| modules | anaconda3/2024.10-1, cuda/12.6.1 (D), cuda-h100/13.3.1, cuda-l40s, cuda-v100/12.9.2, AI/pytorch_23.02 |
| conda | `~/.conda/envs/my_env`, `$PROJECT/envs/battery` (plain venv-style python) |
| `interact` | `/opt/packages/interact/bin/interact -gpu -t ... -A ...` (salloc wrapper) |

GPU inventory (`--gres=gpu:<type>:N`; node features usable with `-C`):

| type | nodes | per node | mem/node |
|---|---|---|---|
| `v100-16` | 9 (v025-v033) | 8 GPU, 40c | 192 GB |
| `v100-32` | 23 (v002-v024) + 1 DGX-2 16-GPU (v034) | 8 GPU, 40c | 515 GB |
| `h100-80` | 10 (w001-w010) | 8 GPU, 104c | 2 TB |
| `l40s-48` | 3 (gl001-003) | 8 GPU, 192c | 1 TB |

Partitions the user can use:

| partition | limits | notes |
|---|---|---|
| `GPU-shared` | MaxNodes 1, MaxWall 2 d, DefMemPerGPU 63000 MB, OverSubscribe 4 | the workhorse; **3,434 pending h100-80:1 jobs** at survey; test-only waits: v100-32 ~2.6 d, h100-80 ~2.6 d, l40s ~2.7 d, v100-16 ~3 d |
| `GPU` | exclusive whole nodes, MaxWall 2 d, GrpTRES gpu=64,node=8 | test-only wait for v100-32:8 ~13 h |
| `GPU-small` | node v001 only (8x v100-32), MaxWall **8 h**, MaxJobsPU 2, MaxSubmit 10, GrpTRES gpu=16 | **fast lane**: test-only wait ~20 min |
| `RM-shared` (`--qos=low`) | 128c/256 GB nodes, DefMemPerCPU 1900 | CPU work; user's battery scripts use `--ntasks-per-node=4`, starts immediately |
| `RM` (`--qos=low`) | exclusive 128c nodes | |

User job style (`llm_finetune/slurm/*.sbatch`, logs in `logs/slurm/%x_%j.out`):

```
#SBATCH --partition=GPU-shared
#SBATCH --account=mch250030p
#SBATCH --gres=gpu:h100-80:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH --time=04:00:00
#SBATCH --qos=gpu
set -euo pipefail
module load cuda/12.6.1; module load anaconda3/2024.10-1; conda activate my_env
cd /ocean/projects/mch250030p/wxu7/llm_finetune
export PYTHONPATH=...; export HF_HOME=/ocean/projects/mch250030p/wxu7/hf_models
python scripts/....py ...
```

Recent history shows FAILED (exit 1), TIMEOUT at the 8 h wall, and CANCELLED-by-user jobs on GPU-shared with 2x h100;
many short RM-shared `--qos=low` jobs. Results are pulled to `D:\LLM_FINETUNE\{logs,outputs,wandb,figures,emnlp_2026}`
with `scp -r` from `data.bridges2.psc.edu`.

## Design implications

- Auth: password from OS keyring; asyncssh answers keyboard-interactive. Keep one connection per cluster, ≤8 sessions.
- Login nodes are shared; keep remote helper work cheap (batched `squeue`/`sacct` every 30-60 s, not per job).
- Preemption exists only on TRACE `batch`; always inject `--requeue` and `--signal=B:USR1@<grace>` there and record
  `Restarts` from `scontrol show job`. On Bridges-2 the relevant failure modes are TIMEOUT and OOM, not preemption.
- Balancing targets are per (cluster, partition, gres, qos) tuples: TRACE batch / biosimmlab / cpuonly;
  Bridges-2 GPU-shared by GPU type / GPU-small (≤8 h) / GPU exclusive / RM-shared low. Score with `sbatch --test-only`
  estimated start, pending depth per gres, SU cost (Bridges-2 only, 482 SU left), and user policy caps
  (e.g. max concurrent jobs on `biosimmlab`).
- Transfers: SFTP everywhere; tar-stream for many small files; prefer `data.bridges2.psc.edu` for bulk; check
  quota headroom (`/ocean` at 95%) before uploading; results pulled by glob/manifest, not whole trees.
- `rsync` cannot be assumed (absent on Bridges-2 login node).

## DRC lab machine (`drc.lan.local.cmu.edu`, user wxu) — no scheduler

Not a cluster: one box, no queue, no accounting, shared by whoever logs in. Configured as `scheduler="none"`
(design §14), which is what makes slurm-mcp arbitrate its GPUs by etiquette instead of asking a scheduler to.

Surveyed **2026-09-12 through slurm-mcp itself** (`scripts/collect_fixtures.py drc --host` plus a full
submit → monitor → logs → collect → allocate → release run). `tests/fixtures/drc/` holds the captured output.

| item | value |
|---|---|
| machine | Dell Precision 7960 Tower; `hostname -f` answers `drc-Precision-7960-Tower` (not an FQDN) |
| OS | Ubuntu 22.04.5 LTS, kernel 6.8.0-138-generic, x86_64 |
| GPUs | 4 × NVIDIA RTX 4000 Ada Generation, 20475 MiB each, driver 615.71.09, compute mode Default, persistence on |
| idle baseline | devices 0–2 at 15 MiB; **device 3 at 280 MiB** (it drives a console) — under the 512 MiB occupancy threshold, so slurm-mcp will use it. `--gpus-exclude 3` if you would rather it did not |
| CPU / RAM | 24 threads, Intel Xeon w5-3423; 93.4 GB RAM (87 GB available), 2 GB swap |
| load | 5–10 over the survey, uptime ~47 h — someone else is usually doing something |
| disk | **one filesystem**: `/` on `/dev/nvme0n1p3`, 970 GB, **91 % full, 86 GB free**. `$HOME` and the control root are both on it, so there is no roomier volume to point `--remote-root` at. The §5.5 quota guard warns before an upload fills it |
| CUDA | `nvcc` is **not on PATH**, but `/usr/local/cuda{,-12,-12.8,-13,-13.2}` exist — a conda/pip torch brings its own runtime. `cluster_status` reports the newest toolkit and says nvcc is missing |
| tools | `setsid`, `flock`, `rsync`, `python3`, `git`, `free`, `uptime`, `tar`, `timeout` present; **`jq`, `conda`, `uv`, `module`, `docker`, `tmux` absent** — use a venv or an absolute conda path in `setup` |
| other users | yes. `chaneuis` was logged in throughout; expect a training run to appear on a device without warning |
| auth | password, like both clusters: `slurm-mcp auth set drc` in your own terminal |
| note | `$HOME/.slurm-mcp` on drc is **also used by a slurm-mcp installation that runs on drc** (its own `config.json` manages `trace`, its own `state.db`). Harmless — the helper `bin/<sha8>` directories are content-addressed and `jobs/<handle>` is only written by a client treating drc as a machine — and a reused `jobs/<handle>` is now safe anyway because the launcher checks the attempt token (§14.4) |

Setup, as actually created (no `--remote-root`: everything is on the one 91 %-full volume, so work goes under
`$HOME` and `collect_results` brings results back to the laptop):

```powershell
.\.venv\Scripts\slurm-mcp.exe host add drc --host drc.lan.local.cmu.edu --user wxu
.\.venv\Scripts\slurm-mcp.exe auth set drc   # your own terminal; nothing else can feed it a password
.\.venv\Scripts\slurm-mcp.exe test drc
```

What the live run proved (2026-09-12, all of it through the registered MCP tools):

- discovery, `cluster_status` with per-device occupancy, `run_command`;
- `submit_job` with `gpus=1` → `RUNNING` immediately with a pid as its id, `CUDA_VISIBLE_DEVICES=0` pinned and
  seen by the payload, → `COMPLETED` rc 0 with `wrap.sh`'s banner in the log, events `submitted`/`started`/
  `completed`, the device claim released;
- `collect_results` bringing back the declared output and the log;
- `allocate` + `alloc_run` on a held device, then release, with nothing of ours left running afterwards.

Three bugs the real machine exposed that the fake one could not (all fixed, all now covered by tests):

1. **Paths derived before discovery kept `$HOME`.** Every fake-host profile sets an absolute `remote_root`; drc
   has none, so the run script died on a single-quoted `source '$HOME/...'` (job `LOST`) and every output glob
   matched nothing. The submit path now re-derives paths once caps are in, as the cluster path already did.
2. **A reused ctrl dir adopted the previous attempt's pid.** Handles restart at `j1` when `state.db` is lost, and
   `host-launch.sh` treated any existing pid file as its own: it answered "already launched" and the tick then
   read the *old* `status.json` and reported the new job `COMPLETED` without running it. The launcher now checks
   `<ctrl>/token` and clears a stale attempt's files.
3. **`collect_results` returned nothing for a job that had just finished.** Transfers skip files modified in the
   last 15 s in case they are still being written; a machine job starts and ends inside one tool call, so that
   guard hid every output. A terminal job is not writing, so the collect now waits the window out once.

Things worth knowing before running work there:

- **Pick devices, do not assume them.** `cluster_status('drc', detail='gpus')` names the occupant of every busy
  device. A job asking for GPUs that are all taken is held `QUEUED` in the ledger and started by a later tick.
- **`--max-gpus` is the etiquette cap** on a shared box: with four devices and two lab members, `--max-gpus 2`
  keeps slurm-mcp from taking the machine.
- **`time` is enforced by us, not by a scheduler**: `run.sh` signals the wrapper at the limit (§14.4), so a job
  that runs over is reported `TIMEOUT` exactly as on a cluster — but nothing stops a process slurm-mcp did not
  start, and nothing requeues anything.

## CMU Orchard (`orchard-login-001`, user wxu2) — behind Google Cloud IAP

A Google Cluster Toolkit deployment: 37 H100 nodes in project `cmu-gpu-cloud`, zone `us-central1-c`. The login
node has no public SSH (its public IP answers nothing on port 22); every connection runs through
`gcloud compute start-iap-tunnel orchard-login-001 22 --listen-on-stdin` as an SSH ProxyCommand, with OS Login
(POSIX username = Andrew ID) and the key `gcloud compute ssh` generates. Profile: `cluster add orchard
--iap-tunnel --gcloud-project cmu-gpu-cloud --gcloud-zone us-central1-c --account ccm`.

Surveyed **2026-10-06 through slurm-mcp itself**: connection through the tunnel (1.9–3.6 s to a prompt),
discovery, `cluster_status`, `plan_job`, `remote_ls`, `run_command`, SFTP; `scripts/collect_fixtures.py orchard`
captured `tests/fixtures/orchard/`. No job ran: a 1-GPU `sbatch --test-only` was quoted a two-day wait on
`advanced` and nine days on `preempt` (344 pending there that afternoon). It found three bugs the 22.05
fixtures could not (below).

| item | value |
|---|---|
| OS / SLURM | Ubuntu 24.04.4, **SLURM 26.05.2** (the other clusters are 22.05.11); `AccountingStorageEnforce=associations,limits,qos` |
| login node | 8 CPU / 62 GB; **root disk 99 % full (1.7 GB free)** — nothing of ours may land outside `$HOME` or `/project` |
| home | `/home/wxu2` on NFS (`10.16.0.2:/exports/homedir`, 5 TB, 73 % used) with a **25 GB hard quota per user** that `df` cannot see and `quota` does not print (hence `quota_limits={"$HOME": 25}`, measured with `du`); no SCRATCH/PROJECT env |
| storage (per the ORCHARD wiki) | `/tmp`: 6 TB local SSD, **compute nodes only**, for running jobs. `/project/community`: 10 TB shared by the community partitions (`10.73.0.66:/nfscommunity`, 34 % used), per-user dirs `/project/community/<user>` (0700), **completely cleaned out every two weeks** (calendar on the wiki). `/project/flame`: 30 TB for FLAME members, 100 GB guaranteed per user, excess purged Mondays. A Google Cloud bucket can be paid for. |
| profile choice | `remote_root=/project/community/wxu2` (the only place with room), `control_root=/home/wxu2/.slurm-mcp` (small, survives the purge: rc files, locks, logs), `quota_limits={"$HOME": 25}`, a `notes` line about the purge so every `clusters()` call repeats it. **Collect results before the purge; keep sources in `$HOME`.** |
| account / groups | account `ccm`, groups `users` (100) and `community` (5003); fairshare 0.71 |
| associations | **one per partition**: `ccm/advanced` → `adv_4gpu_qos`, `ccm/preempt` → `preempt_qos`. Nothing else, so only those two partitions are usable (`debug`, `general`, `bootstrap`, `flame` each demand a QOS this account lacks) |
| preemption | `PreemptType=preempt/qos`, `PreemptMode=REQUEUE`, **`JobRequeue=1`** (the opposite of TRACE), `KillWait=30s`, `preempt_qos` GraceTime 120 s; every other QOS preempts `preempt_qos` |
| nodes | 208 CPU, 1.86 TB RAM, `gpu:8` **untyped** (`--gres=gpu:N`, no type), `DefMemPerCPU=8944`; `select/cons_tres` `CR_CORE_MEMORY` |
| scheduling | `sched/backfill`, `MinJobAge=300s`, `MaxArraySize=1001`, `MaxJobCount=10000`, `MessageTimeout=30s` → `cmd_timeout_s` 120; `PriorityWeightPartition=10000` dominates |
| charging | no `TRESBillingWeights`, no SU figures in `sshare`: every partition reports `charge=free` |
| tools | `jq`, `tar`, `rsync`, `seff`, `gsutil`, `flock`, `setsid`; modules: only `openmpi/v4.1.x`; `/opt/nvidia`, `/opt/apps` |

Partitions (`scontrol show partition`, QOS from `sacctmgr show qos`):

| partition | nodes | max time | tier | QOS (per-user caps) | usable by ccm |
|---|---|---|---|---|---|
| `preempt` (default) | community-[0-4] + flame-[0-31] (37, 296 GPUs) | **2 d** (default 3 h) | 1, `PreemptMode=REQUEUE` | `preempt_qos`: 32 GPUs / 4 nodes, 24 jobs, 50 submits | **yes** |
| `advanced` | community-[0-4] (5, 40 GPUs) | 1 d | 5 | `adv_4gpu_qos`: 4 GPUs / 1 node, 6 jobs, 12 submits | **yes** |
| `general` | community-[0-4] | 12 h | 5 | `general_qos`: 1 GPU, 1 job | no |
| `bootstrap` | community-[0-4] | 30 min | 5 | `bootstrap_qos`: 1 GPU, 1 job | no |
| `debug` | flame-[0-31], exclusive | 1 h | 2 | `debug_qos`: 16 GPUs / 2 nodes, 4 jobs | no |
| `flame` | flame-[0-31], exclusive | 28 d | 5 | `flame-*_qos` by allocation | no |

What it taught slurm-mcp:

- **Transport.** asyncssh's `proxy_command=` merges the child's stderr into the SSH stream; a `gcloud` warning
  after the handshake corrupts the session and it sits until the keepalives give up (two minutes, measured with
  a chatty relay against drc). `transport.ProxyTunnel` feeds only stdout to the connection and keeps stderr for
  diagnostics, so an expired Google session is reported as *run `gcloud auth login`* instead of "unreachable".
  There is no TCP to probe, so `requires_vpn_hint` is refused next to `proxy_command`, and the host-key side
  file records the pseudo address `proxy`.
- **Associations are per partition here.** Discovery used to read one "primary" association and judged every
  partition by it, which left the default partition inaccessible and without a QOS. `discovery.assoc_for`
  now picks the row naming the partition (then the account's partition-less row, then the primary).
- **GPUs are untyped.** `gpu:8` with no type gave the placer nothing to enumerate (it built one candidate per
  gres *type*) and its feasibility check refused untyped GPU targets outright, so `plan_job` returned no
  options at all. A GPU partition without types now yields one untyped target, rendered `--gres=gpu:N`, with
  the per-node count and the per-job cap checked against the untyped figures.
- **26.05 changed the `--test-only` line**: `sbatch: Job N to start at 2026-10-15T11:02:19 a using 2 ...` has a
  stray token after the timestamp. The 22.05 regex rejected it and `plan_job` silently fell back to queue
  depth; the parser now absorbs it (`tests/fixtures/orchard/sbatch_test_only_ok.err`).
- `JobRequeue=1` means a preempted `preempt` job is requeued without `--requeue`; `wrap.sh`'s restart counting
  applies as on TRACE, with a 120 s grace instead of 300 s.
- The queue is deep and `preempt` is the only big pool: `plan_job` will rank `advanced` (5 nodes, 4 GPUs per
  user) for anything that fits a day, and `preempt` for longer runs that can survive a requeue.
