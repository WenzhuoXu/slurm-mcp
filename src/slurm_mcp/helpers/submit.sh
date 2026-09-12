#!/bin/bash
# slurm-mcp submit.sh v2.  Usage: submit.sh <ctrl_dir> <token> -- <sbatch args...> <script>
# Output: first line "JOBID <id>" or "ERR <rc>", then sbatch's stderr.  Always exits 0 (the caller parses the first line).
# The recorded job id counts as OURS only while <ctrl>/token holds the token we were given.  A ctrl dir is named
# after the handle (jobs/<handle>/a<n>) and handles restart at j1 whenever state.db is lost or recreated, so a
# later attempt can land in a directory a previous one filled; adopting its id would report a long-finished job
# as this attempt and reconcile the new handle against that job's sacct row.  Measured on the host path first
# (design section 14.4), where the same shape reported a job COMPLETED that never ran.
CTRL="$1"; TOKEN="$2"; shift 2; [ "${1:-}" = "--" ] && shift
export SLURM_TIME_FORMAT=%s LC_ALL=C
mine() { [ -s "$CTRL/jobid" ] && [ "$(cat "$CTRL/token" 2>/dev/null)" = "$TOKEN" ]; }
[ -d "$CTRL" ] || { echo "ERR 2"; echo "no ctrl dir $CTRL"; exit 0; }
if mine; then echo "JOBID $(cat "$CTRL/jobid")"; exit 0; fi       # an earlier (lost) call already submitted this attempt
n=0; until mkdir "$CTRL/.submit.lock" 2>/dev/null; do n=$((n+1)); [ "$n" -ge 30 ] && { echo "ERR 3"; echo "lock timeout"; exit 0; }; sleep 1; done
trap 'rmdir "$CTRL/.submit.lock" 2>/dev/null' EXIT
if mine; then echo "JOBID $(cat "$CTRL/jobid")"; exit 0; fi
# A previous attempt left this directory behind: its id, exit status, heartbeat and control flags would all be
# read as ours, so they go before the token that claims the directory.
rm -f "$CTRL/jobid" "$CTRL/status.json" "$CTRL/heartbeat" "$CTRL/cancel.requested" \
      "$CTRL/requeue.requested" "$CTRL/release" 2>/dev/null
printf '%s\n' "$TOKEN" > "$CTRL/token.tmp.$$" && mv -f "$CTRL/token.tmp.$$" "$CTRL/token"
for try in 1 2 3; do
  OUT=$(sbatch --parsable "$@" 2>"$CTRL/submit.err"); RC=$?
  if [ $RC -eq 0 ] && [ -n "$OUT" ]; then
    printf '%s\n' "${OUT%%;*}" > "$CTRL/jobid.tmp.$$" && mv -f "$CTRL/jobid.tmp.$$" "$CTRL/jobid"
    echo "JOBID ${OUT%%;*}"; cat "$CTRL/submit.err"; exit 0                        # warnings, if any, follow
  fi
  if grep -qiE 'socket timed out|unable to contact|zero bytes' "$CTRL/submit.err"; then sleep 10; continue; fi
  break
done
echo "ERR $RC"; cat "$CTRL/submit.err"; exit 0
