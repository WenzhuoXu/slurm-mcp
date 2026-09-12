#!/bin/bash
# slurm-mcp host-launch.sh v1 — starts a job on a machine with no scheduler (design section 14.4).
# Usage: host-launch.sh <ctrl_dir> <token> -- <run script>
# Output: first line "PID <pid>" or "ERR <rc>", then any diagnostics.  Always exits 0 (the caller parses line 1).
# Idempotent, like submit.sh: the pid file is the record of "the payload was started", but it counts as OURS only
# while <ctrl>/token holds the token we were given. A second call for the same attempt returns that pid and starts
# nothing, so a reply lost to a dropped connection can never run the payload twice; a call for a *different*
# attempt in a reused directory (handles restart at j1 when state.db is lost, and the ctrl dir is named after the
# handle) clears the previous attempt's files instead of adopting its long-finished pid and status.
# <run script> writes its own $$ into <ctrl>/pid as its first action, because `setsid prog` forks when the caller
# is already a process-group leader and then $! names setsid, not the payload.
# Env: SLURM_MCP_STDOUT / SLURM_MCP_STDERR (append targets; default <ctrl>/stdout, stderr merged into stdout).
CTRL="$1"; TOKEN="$2"; shift 2; [ "${1:-}" = "--" ] && shift
RUN="${1:-}"
export LC_ALL=C
mine() { [ -s "$CTRL/pid" ] && [ "$(cat "$CTRL/token" 2>/dev/null)" = "$TOKEN" ]; }
[ -d "$CTRL" ] || { echo "ERR 2"; echo "no ctrl dir $CTRL"; exit 0; }
if mine; then echo "PID $(cat "$CTRL/pid")"; echo "already launched"; exit 0; fi
n=0; until mkdir "$CTRL/.launch.lock" 2>/dev/null; do n=$((n+1)); [ "$n" -ge 30 ] && { echo "ERR 3"; echo "lock timeout"; exit 0; }; sleep 1; done
trap 'rmdir "$CTRL/.launch.lock" 2>/dev/null' EXIT
if mine; then echo "PID $(cat "$CTRL/pid")"; echo "already launched"; exit 0; fi
[ -r "$RUN" ] || { echo "ERR 4"; echo "no run script $RUN"; exit 0; }
OUT="${SLURM_MCP_STDOUT:-$CTRL/stdout}"; ERR="${SLURM_MCP_STDERR:-}"
mkdir -p "$(dirname "$OUT")" 2>/dev/null
[ -n "$ERR" ] && mkdir -p "$(dirname "$ERR")" 2>/dev/null
# A previous attempt left this directory behind: its pid, exit status, heartbeat and cancel flag would all be
# read as ours, so they go before the token that claims the directory.
rm -f "$CTRL/pid" "$CTRL/status.json" "$CTRL/jobid" "$CTRL/heartbeat" "$CTRL/cancel.requested" \
      "$CTRL/requeue.requested" "$CTRL/release" 2>/dev/null
printf '%s\n' "$TOKEN" > "$CTRL/token.tmp.$$" && mv -f "$CTRL/token.tmp.$$" "$CTRL/token"
LAUNCH=cat; command -v setsid >/dev/null 2>&1 && LAUNCH=setsid
if [ -n "$ERR" ]; then
  if [ "$LAUNCH" = setsid ]; then setsid bash "$RUN" >> "$OUT" 2>> "$ERR" < /dev/null &
  else nohup bash "$RUN" >> "$OUT" 2>> "$ERR" < /dev/null & fi
else
  if [ "$LAUNCH" = setsid ]; then setsid bash "$RUN" >> "$OUT" 2>&1 < /dev/null &
  else nohup bash "$RUN" >> "$OUT" 2>&1 < /dev/null & fi
fi
SHPID=$!
disown "$SHPID" 2>/dev/null
# the run script records its own pid; wait up to 10 s for it (a slow NFS mkdir, a loaded machine)
n=0; while [ "$n" -lt 100 ]; do [ -s "$CTRL/pid" ] && break; sleep 0.1; n=$((n+1)); done
if [ -s "$CTRL/pid" ]; then echo "PID $(cat "$CTRL/pid")"; exit 0; fi
# it may still come up, so record what we started and let the monitor confirm from status.json
printf '%s\n' "$SHPID" > "$CTRL/pid.tmp.$$" && mv -f "$CTRL/pid.tmp.$$" "$CTRL/pid"
echo "PID $SHPID"; echo "run script wrote no pid file within 10s; reporting the launcher pid"
exit 0
