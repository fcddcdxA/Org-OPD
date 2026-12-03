#!/usr/bin/env bash
# watch_org_opd.sh — supervise the org_opd training and resume it from the
# latest verl checkpoint when it crashes or hangs.
#
# How it works
#   1. Finds the live `org_opd.sh` launcher for this project (or, if none is
#      running, the most recently checkpointed experiment).
#   2. Polls the launcher PID and the run's TensorBoard event file.
#   3. If the launcher exits before training is complete, or if no progress is
#      written for HANG_TIMEOUT seconds, it stops the leftover Ray processes
#      and relaunches the script with the SAME experiment name and checkpoint
#      directory. verl's trainer.resume_mode=auto then resumes from
#      <ckpt dir>/latest_checkpointed_iteration.txt.
#   4. Exits when the run completes (latest checkpoint reaches the total step
#      count, or the progress bar shows 100%) or gives up after MAX_RESTARTS.
#
# The relaunch uses a generated copy of org_opd.sh with two exports injected
# right before the python command (logs/watchdog/org_opd.sh), because the
# original script timestamps EXPERIMENT_NAME/CKPT_PATH on every start.
#
# Usage
#   bash watch_org_opd.sh                                     # foreground
#   tmux new-session -d -s org_opd_watchdog "bash watch_org_opd.sh"
#   tail -f logs/watchdog/watchdog_*.log                      # follow actions
#   touch logs/watchdog/STOP                                  # stop supervising
#   ORG_OPD_DRY_RUN=1 bash watch_org_opd.sh                   # one-shot self-check
#
# Environment
#   ORG_OPD_RUN_NAME     pin the experiment name (default: auto-detect)
#   ORG_OPD_CKPT_PATH    pin the checkpoint dir (default: checkpoint/<run name>)
#   ORG_OPD_TOTAL_STEPS  pin total training steps for completion detection
#   ORG_OPD_CONDA_ENV    conda env used for training (default: opd; auto-detected
#                        from a live run when possible)
#   ORG_OPD_CONDA_SH     conda activation script (default: the cluster-wide one)
#   ORG_OPD_PYTHONPATH   PYTHONPATH for training (default: <project>/verl)
#   ORG_OPD_ENV_BIN      extra bin dir prepended to PATH (default: env's bin)
#   ORG_OPD_WATCH_DIR    state/log dir (default: logs/watchdog)
#   POLL_INTERVAL        seconds between checks (default 60)
#   HANG_TIMEOUT         max seconds without progress (default 1800)
#   MAX_RESTARTS         total restarts before giving up (default 20)
#   MAX_FAST_FAILURES    consecutive restarts that make < MIN_PROGRESS_STEPS
#                        new steps before giving up (default 5)
#   MIN_PROGRESS_STEPS   steps a restart must add to count as progress (default 3)
#   TMUX_SESSION         tmux session that hosts the training (default org_opd)
#
# Notes
#   * The watchdog assumes it owns the org_opd training in this project: it
#     stops project-local main_ppo processes before relaunching.
#   * Stopping the watchdog leaves the training running.

set -uo pipefail

PROJECT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
cd "$PROJECT_DIR" || { echo "cannot cd to $PROJECT_DIR" >&2; exit 1; }

WATCH_DIR=${ORG_OPD_WATCH_DIR:-$PROJECT_DIR/logs/watchdog}
mkdir -p "$WATCH_DIR" "$WATCH_DIR/run_logs"

POLL_INTERVAL=${POLL_INTERVAL:-60}
HANG_TIMEOUT=${HANG_TIMEOUT:-1800}
MAX_RESTARTS=${MAX_RESTARTS:-20}
MAX_FAST_FAILURES=${MAX_FAST_FAILURES:-5}
MIN_PROGRESS_STEPS=${MIN_PROGRESS_STEPS:-3}
TMUX_SESSION=${TMUX_SESSION:-org_opd}

WRAPPER="$WATCH_DIR/org_opd.sh"
LAUNCHER_SCRIPT="$WATCH_DIR/launch_training.sh"

CONDA_SH=${ORG_OPD_CONDA_SH:-/data/apps/apps/Miniconda3/latest/etc/profile.d/conda.sh}
CONDA_ENV=${ORG_OPD_CONDA_ENV:-opd}
TRAIN_PYTHONPATH=${ORG_OPD_PYTHONPATH:-$PROJECT_DIR/verl}
TRAIN_ENV_BIN=${ORG_OPD_ENV_BIN:-}
if [ -z "$TRAIN_ENV_BIN" ]; then
    cand="$HOME/.conda/envs/$CONDA_ENV/bin"
    [ -x "$cand/python3" ] && TRAIN_ENV_BIN="$cand"
fi

LAUNCHER_PID=""
LAUNCH_STARTED_AT=0
LAUNCH_CKPT_STEP=0
LAUNCH_PENDING_UNTIL=0
LAST_PROGRESS_TS=0
LAST_PROGRESS_AT=0
HAVE_PROGRESS_SIGNAL=0
FAST_FAILURES=0
RESTARTS=0

WATCH_LOG="$WATCH_DIR/watchdog_$(date +%Y%m%d_%H%M%S).log"
LOCK_DIR="$WATCH_DIR/watchdog.lock"

log() {
    local line
    line="[$(date '+%F %T')] $*"
    printf '%s\n' "$line"
    printf '%s\n' "$line" >>"$WATCH_LOG"
}

cleanup() {
    log "watchdog stopping (any live training is left running)"
    rm -rf "$LOCK_DIR"
}
trap cleanup EXIT
trap 'exit 143' INT TERM

acquire_lock() {
    if mkdir "$LOCK_DIR" 2>/dev/null; then
        echo $$ >"$LOCK_DIR/pid"
        return 0
    fi
    local pid
    pid=$(cat "$LOCK_DIR/pid" 2>/dev/null || true)
    if [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null; then
        echo "another watchdog is already running (pid $pid)" >&2
        return 1
    fi
    rm -rf "$LOCK_DIR"
    mkdir "$LOCK_DIR"
    echo $$ >"$LOCK_DIR/pid"
}

# ---------------------------------------------------------------------------
# discovery helpers
# ---------------------------------------------------------------------------

# PID of the `bash .../org_opd.sh` launcher belonging to this project.
find_launcher_pid() {
    local pid cmd argv
    while read -r pid; do
        [ -n "$pid" ] || continue
        [ "$pid" = "$$" ] && continue
        cmd=$( { tr '\0' ' ' </proc/"$pid"/cmdline; } 2>/dev/null ) || continue
        read -r -a argv <<<"$cmd"
        [ "${#argv[@]}" -eq 2 ] || continue
        case "${argv[1]}" in
            */org_opd.sh | org_opd.sh) ;;
            *) continue ;;
        esac
        [ "$(readlink /proc/"$pid"/cwd 2>/dev/null)" = "$PROJECT_DIR" ] || continue
        printf '%s\n' "$pid"
        return 0
    done < <(pgrep -u "$(id -u)" -f '(^|[ /])org_opd\.sh( |$)' 2>/dev/null)
    return 1
}

# Python training child of the launcher (direct child, or one level deeper
# when the launcher is wrapped).
find_python_child() {
    local launcher=$1 pid cpid cmd
    for pid in $(pgrep -P "$launcher" 2>/dev/null); do
        cmd=$( { tr '\0' ' ' </proc/"$pid"/cmdline; } 2>/dev/null ) || continue
        case "$cmd" in *verl.trainer.main_ppo*) printf '%s\n' "$pid"; return 0 ;; esac
    done
    for pid in $(pgrep -P "$launcher" 2>/dev/null); do
        for cpid in $(pgrep -P "$pid" 2>/dev/null); do
            cmd=$( { tr '\0' ' ' </proc/"$cpid"/cmdline; } 2>/dev/null ) || continue
            case "$cmd" in *verl.trainer.main_ppo*) printf '%s\n' "$cpid"; return 0 ;; esac
        done
    done
    return 1
}

# Value of a hydra override like trainer.experiment_name=... in the cmdline.
parse_arg() {
    { tr '\0' '\n' </proc/"$1"/cmdline; } 2>/dev/null | sed -n "s/^$2=//p" | head -1
}

pane_snapshot() {
    tmux list-panes -s -t "$TMUX_SESSION" -F '#{window_index}.#{pane_index}' 2>/dev/null |
        while read -r p; do
            tmux capture-pane -p -t "$TMUX_SESSION:$p" -S -800 2>/dev/null
            printf '\n'
        done
}

# Total step count printed by verl ("Total training steps: N") or the tqdm bar.
detect_total_steps() {
    local snap total
    snap=$(pane_snapshot | tr '\r' '\n')
    total=$(printf '%s\n' "$snap" | grep -oE 'Total training steps: *[0-9]+' | tail -1 | grep -oE '[0-9]+$')
    if [ -z "$total" ]; then
        total=$(printf '%s\n' "$snap" | grep -oE 'Training Progress: *[0-9]+%\|[^|]*\| *[0-9]+/[0-9]+' | tail -1 | grep -oE '[0-9]+/[0-9]+$' | cut -d/ -f2)
    fi
    printf '%s' "$total"
}

# Newest checkpointed experiment dir (only dirs with a latest-iteration file).
newest_checkpoint_run() {
    local d
    for d in $(ls -dt "$PROJECT_DIR"/checkpoint/*/ 2>/dev/null); do
        if [ -f "${d}latest_checkpointed_iteration.txt" ]; then
            basename "${d%/}"
            return 0
        fi
    done
    return 1
}

latest_ckpt_step() {
    local f="$CKPT_DIR/latest_checkpointed_iteration.txt" v=""
    if [ -f "$f" ]; then v=$(tr -dc '0-9' <"$f" 2>/dev/null); fi
    printf '%s' "${v:-0}"
}

# Last global step visible in a training log written since $1 (0 if none).
log_latest_step() {
    local since=${1:-0} f m best="" best_m=-1
    for f in "$WATCH_DIR"/run_logs/run_*.log; do
        [ -e "$f" ] || continue
        m=$(stat -c %Y "$f" 2>/dev/null || echo 0)
        [ "$m" -ge "$since" ] || continue
        if [ "$m" -gt "$best_m" ]; then best=$f; best_m=$m; fi
    done
    [ -n "$best" ] || { printf '0'; return; }
    tr '\r' '\n' <"$best" 2>/dev/null |
        grep -oE 'Training Progress: *[0-9]+%\|[^|]*\| *[0-9]+/[0-9]+' |
        tail -1 | grep -oE '\| *[0-9]+/' | tr -dc '0-9'
}

progress_ts() {
    local ts=0 t d
    for d in "$TB_DIR" "$CKPT_DIR"; do
        [ -d "$d" ] || continue
        t=$(find "$d" -type f -printf '%T@\n' 2>/dev/null | sort -n | tail -1)
        t=${t%.*}
        if [ -n "$t" ] && [ "$t" -gt "$ts" ]; then ts=$t; fi
    done
    printf '%s' "$ts"
}

# ---------------------------------------------------------------------------
# restart machinery
# ---------------------------------------------------------------------------

kill_tree() {
    local pid=$1 sig=$2 child
    for child in $(pgrep -P "$pid" 2>/dev/null); do
        kill_tree "$child" "$sig"
    done
    kill -"$sig" "$pid" 2>/dev/null || true
}

project_python_pids() {
    local pid
    for pid in $(pgrep -u "$(id -u)" -f 'verl\.trainer\.main_ppo' 2>/dev/null); do
        [ "$pid" = "$$" ] && continue
        [ "$(readlink /proc/"$pid"/cwd 2>/dev/null)" = "$PROJECT_DIR" ] && printf '%s\n' "$pid"
    done
}

capture_crash_pane() {
    local reason=$1 f
    f="$WATCH_DIR/crash_$(date +%Y%m%d_%H%M%S)_${reason}.txt"
    if tmux has-session -t "$TMUX_SESSION" 2>/dev/null; then
        pane_snapshot >"$f" 2>/dev/null || true
        log "captured tmux scrollback to $f"
    fi
}

stop_training() {
    local pid i
    if pid=$(find_launcher_pid); then
        LAUNCHER_PID=$pid
    fi
    if [ -n "${LAUNCHER_PID:-}" ] && kill -0 "$LAUNCHER_PID" 2>/dev/null; then
        log "stopping launcher pid=$LAUNCHER_PID"
        kill_tree "$LAUNCHER_PID" TERM
        for i in $(seq 1 15); do
            kill -0 "$LAUNCHER_PID" 2>/dev/null || break
            sleep 1
        done
        kill -0 "$LAUNCHER_PID" 2>/dev/null && kill_tree "$LAUNCHER_PID" KILL
    fi
    for pid in $(project_python_pids); do
        log "stopping leftover python pid=$pid"
        kill -TERM "$pid" 2>/dev/null || true
    done
    sleep 10
    for pid in $(project_python_pids); do
        kill -KILL "$pid" 2>/dev/null || true
    done
    LAUNCHER_PID=""
    log "stopping ray"
    timeout 120 ray stop --force >/dev/null 2>&1 || true
}

wait_for_gpu() {
    local i used
    for i in $(seq 1 12); do
        used=$(timeout 15 nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | sort -n | tail -1)
        case "$used" in '' | *[!0-9]*) return 0 ;; esac
        [ "$used" -lt 8000 ] && return 0
        log "waiting for GPU memory to be released (max used=${used}MiB)"
        sleep 10
    done
    log "WARNING: GPUs still hold memory, launching anyway"
}

# Copy org_opd.sh and inject resumable EXPERIMENT_NAME / CKPT_PATH right
# before the training invocation. The copy is regenerated on every launch so
# edits to org_opd.sh are picked up.
generate_wrapper() {
    ORG_SRC="$PROJECT_DIR/org_opd.sh" ORG_DST="$WRAPPER" python3 - <<'PY'
import os
import pathlib
import sys

src = pathlib.Path(os.environ["ORG_SRC"]).read_text()
anchor = "\npython3 -m verl.trainer.main_ppo \\\n"
if src.count(anchor) != 1:
    sys.exit(f"cannot locate the training invocation in {os.environ['ORG_SRC']}")
inject = """
# --- injected by watch_org_opd.sh: pin experiment/checkpoint so verl resumes ---
export EXPERIMENT_NAME="${ORG_OPD_EXPERIMENT_NAME:?missing ORG_OPD_EXPERIMENT_NAME}"
export CKPT_PATH="${ORG_OPD_CKPT_PATH:?missing ORG_OPD_CKPT_PATH}"
# -----------------------------------------------------------------------------
"""
pathlib.Path(os.environ["ORG_DST"]).write_text(src.replace(anchor, inject + anchor, 1))
PY
    chmod +x "$WRAPPER"
}

# The tmux server does NOT inherit the calling shell's conda/PYTHONPATH
# settings, so the training env is activated explicitly in a generated script.
write_launcher_script() {
    cat >"$LAUNCHER_SCRIPT" <<EOF
#!/usr/bin/env bash
# Generated by watch_org_opd.sh — activates the training environment and runs
# the resumable copy of org_opd.sh with a pinned experiment/checkpoint dir.
CONDA_SH='$CONDA_SH'
CONDA_ENV='$CONDA_ENV'
TRAIN_ENV_BIN='$TRAIN_ENV_BIN'
TRAIN_PYTHONPATH='$TRAIN_PYTHONPATH'
if [ -n "\$CONDA_ENV" ] && [ -f "\$CONDA_SH" ]; then
    source "\$CONDA_SH"
    conda activate "\$CONDA_ENV" || echo "[watch_org_opd] WARN: conda activate \$CONDA_ENV failed"
fi
[ -n "\$TRAIN_ENV_BIN" ] && export PATH="\$TRAIN_ENV_BIN:\$PATH"
[ -n "\$TRAIN_PYTHONPATH" ] && export PYTHONPATH="\$TRAIN_PYTHONPATH\${PYTHONPATH:+:\$PYTHONPATH}"
unset SLURM_JOB_ID
export ORG_OPD_EXPERIMENT_NAME='$RUN_NAME'
export ORG_OPD_CKPT_PATH='$CKPT_DIR'
export LOG_DIR='$WATCH_DIR/run_logs'
if ! python3 -c 'import verl.trainer.main_ppo' >/dev/null 2>&1; then
    echo "[watch_org_opd] FATAL: cannot import verl.trainer.main_ppo"
    echo "  python3   : \$(command -v python3)"
    echo "  env       : \$CONDA_ENV (\$(python3 -c 'import sys; print(sys.prefix)' 2>/dev/null))"
    echo "  PYTHONPATH: \$PYTHONPATH"
    exit 1
fi
exec bash '$WRAPPER'
EOF
    chmod +x "$LAUNCHER_SCRIPT"
}

launch_training() {
    generate_wrapper || { log "FATAL: failed to generate $WRAPPER"; exit 1; }
    write_launcher_script || { log "FATAL: failed to write $LAUNCHER_SCRIPT"; exit 1; }
    rm -f "$WATCH_DIR/last_exit_code"
    local ts cmd
    ts=$(date +%Y%m%d_%H%M%S)
    cmd=$(printf 'bash %q; rc=$?; echo "$rc" > %q; echo "[training exited rc=$rc]"; exec bash' \
        "$LAUNCHER_SCRIPT" "$WATCH_DIR/last_exit_code")

    # Drop previous watchdog launcher windows (their tracebacks were captured).
    tmux list-windows -t "$TMUX_SESSION" -F '#{window_name} #{window_id}' 2>/dev/null |
        awk '$1 ~ /^run_/ {print $2}' |
        while read -r wid; do tmux kill-window -t "$wid" 2>/dev/null || true; done

    if tmux has-session -t "$TMUX_SESSION" 2>/dev/null; then
        tmux new-window -d -t "$TMUX_SESSION:" -n "run_$ts" -c "$PROJECT_DIR" "$cmd"
    else
        tmux new-session -d -s "$TMUX_SESSION" -n "run_$ts" -c "$PROJECT_DIR" "$cmd"
    fi
    tmux select-window -t "$TMUX_SESSION:run_$ts" 2>/dev/null || true
    log "launched training in tmux '$TMUX_SESSION' window run_$ts (checkpoint dir: $CKPT_DIR)"
    LAUNCH_STARTED_AT=$(date +%s)
    LAUNCH_CKPT_STEP=$(latest_ckpt_step)
    LAUNCH_PENDING_UNTIL=$((LAUNCH_STARTED_AT + 240))
    LAST_PROGRESS_TS=$(progress_ts)
    LAST_PROGRESS_AT=$(date +%s)
    HAVE_PROGRESS_SIGNAL=0
    [ "${LAST_PROGRESS_TS:-0}" -gt 0 ] && HAVE_PROGRESS_SIGNAL=1
}

is_complete() {
    local latest=""
    if [ -f "$CKPT_DIR/latest_checkpointed_iteration.txt" ]; then
        latest=$(tr -dc '0-9' <"$CKPT_DIR/latest_checkpointed_iteration.txt" 2>/dev/null)
    fi
    if [ -n "${TOTAL_STEPS:-}" ] && [ -n "$latest" ] && [ "$latest" -ge "$TOTAL_STEPS" ]; then
        log "completion: latest checkpoint step $latest >= total steps $TOTAL_STEPS"
        return 0
    fi
    # NOTE: the exit code is deliberately NOT used here: org_opd.sh ends with
    # `echo`, so it returns 0 even when the training python crashed.
    local snap
    snap=$(pane_snapshot | tr '\r' '\n')
    if [[ "$snap" == *"Training Progress: 100%"* ]]; then
        log "completion: progress bar reached 100%"
        return 0
    fi
    return 1
}

do_restart() {
    local reason=$1 cur_step progressed backoff
    cur_step=$(log_latest_step "$LAUNCH_STARTED_AT")
    [ "${cur_step:-0}" -eq 0 ] && cur_step=$(latest_ckpt_step)
    if [ "$LAUNCH_STARTED_AT" -gt 0 ]; then
        progressed=$((cur_step - LAUNCH_CKPT_STEP))
        if [ "$progressed" -lt "$MIN_PROGRESS_STEPS" ]; then
            FAST_FAILURES=$((FAST_FAILURES + 1))
            log "restart made only $progressed new step(s) (step $cur_step, checkpoint baseline $LAUNCH_CKPT_STEP)"
        else
            FAST_FAILURES=0
        fi
    fi
    if [ "$FAST_FAILURES" -gt "$MAX_FAST_FAILURES" ]; then
        log "FATAL: $FAST_FAILURES consecutive restarts made < $MIN_PROGRESS_STEPS steps; giving up"
        exit 1
    fi
    RESTARTS=$((RESTARTS + 1))
    if [ "$RESTARTS" -gt "$MAX_RESTARTS" ]; then
        log "FATAL: reached MAX_RESTARTS=$MAX_RESTARTS; giving up"
        exit 1
    fi
    log "=== restart #$RESTARTS ($reason) | experiment=$RUN_NAME ==="
    if [ "${ORG_OPD_DRY_RUN:-0}" = "1" ]; then
        log "dry run: would stop leftovers and relaunch here"
        exit 0
    fi
    capture_crash_pane "$reason"
    stop_training
    wait_for_gpu
    if [ "$FAST_FAILURES" -gt 0 ]; then
        backoff=$((30 * FAST_FAILURES))
        [ "$backoff" -gt 300 ] && backoff=300
        log "backing off ${backoff}s after fast failure(s)"
        sleep "$backoff"
    fi
    launch_training
}

# ---------------------------------------------------------------------------
# resolve the experiment to supervise
# ---------------------------------------------------------------------------

if ! acquire_lock; then exit 1; fi
log "watchdog started (pid $$, project $PROJECT_DIR)"

RUN_NAME=${ORG_OPD_RUN_NAME:-}
CKPT_DIR=${ORG_OPD_CKPT_PATH:-}
PROJECT_NAME=OnPolicyDistillation

if LAUNCHER_PID=$(find_launcher_pid); then
    log "attached to live launcher pid=$LAUNCHER_PID"
    # give a just-started launcher a moment to spawn python
    for _ in $(seq 1 10); do
        find_python_child "$LAUNCHER_PID" >/dev/null && break
        sleep 3
    done
    if py=$(find_python_child "$LAUNCHER_PID"); then
        [ -z "$RUN_NAME" ] && RUN_NAME=$(parse_arg "$py" 'trainer.experiment_name')
        [ -z "$CKPT_DIR" ] && CKPT_DIR=$(parse_arg "$py" 'trainer.default_local_dir')
        pn=$(parse_arg "$py" 'trainer.project_name')
        [ -n "$pn" ] && PROJECT_NAME=$pn
        # Learn the interpreter/env of the live run so relaunches match it.
        py_exe=$(readlink -f /proc/"$py"/exe 2>/dev/null || true)
        case "$py_exe" in
            */bin/python*)
                if [ -z "${ORG_OPD_ENV_BIN:-}" ]; then TRAIN_ENV_BIN=${py_exe%/python*}; fi
                ;;
        esac
        if [ -z "${ORG_OPD_PYTHONPATH:-}" ]; then
            detected_pp=$( { tr '\0' '\n' </proc/"$py"/environ; } 2>/dev/null | sed -n 's/^PYTHONPATH=//p' | head -1)
            [ -n "$detected_pp" ] && TRAIN_PYTHONPATH=$detected_pp
        fi
    fi
    # a stale exit-code marker must not be mistaken for this run finishing
    rm -f "$WATCH_DIR/last_exit_code"
else
    log "no live launcher found"
fi

if [ -z "$RUN_NAME" ]; then
    if RUN_NAME=$(newest_checkpoint_run); then
        log "falling back to newest checkpointed experiment: $RUN_NAME"
    else
        log "FATAL: no live training and no checkpointed experiment found; nothing to supervise"
        exit 1
    fi
fi

if [ -z "$CKPT_DIR" ]; then
    CKPT_DIR="$PROJECT_DIR/checkpoint/$RUN_NAME"
fi
case "$CKPT_DIR" in
    /*) ;;
    *) CKPT_DIR="$PROJECT_DIR/$CKPT_DIR" ;;
esac

TB_DIR="$PROJECT_DIR/tensorboard_log/$PROJECT_NAME/$RUN_NAME"
if [ ! -d "$TB_DIR" ]; then
    cand=$(find "$PROJECT_DIR/tensorboard_log" -maxdepth 2 -type d -name "$RUN_NAME" 2>/dev/null | head -1)
    [ -n "$cand" ] && TB_DIR=$cand
fi

TOTAL_STEPS=${ORG_OPD_TOTAL_STEPS:-}
if [ -z "$TOTAL_STEPS" ]; then
    TOTAL_STEPS=$(detect_total_steps)
fi

log "experiment : $RUN_NAME"
log "checkpoint : $CKPT_DIR"
log "tensorboard: $TB_DIR"
log "total steps: ${TOTAL_STEPS:-unknown}"
log "settings   : poll=${POLL_INTERVAL}s hang=${HANG_TIMEOUT}s max_restarts=${MAX_RESTARTS} tmux_session=$TMUX_SESSION"

# Validate the resume wrapper and launcher up front so configuration errors
# surface now instead of at the first crash.
generate_wrapper || { log "FATAL: failed to generate $WRAPPER"; exit 1; }
write_launcher_script || { log "FATAL: failed to write $LAUNCHER_SCRIPT"; exit 1; }
log "resume wrapper ready: $WRAPPER"
log "launcher ready      : $LAUNCHER_SCRIPT"

# ---------------------------------------------------------------------------
# main loop
# ---------------------------------------------------------------------------

LAST_PROGRESS_TS=$(progress_ts)
LAST_PROGRESS_AT=$(date +%s)
[ "${LAST_PROGRESS_TS:-0}" -gt 0 ] && HAVE_PROGRESS_SIGNAL=1

while :; do
    if [ -e "$WATCH_DIR/STOP" ]; then
        log "STOP marker found; exiting"
        exit 0
    fi

    now=$(date +%s)

    if LAUNCHER_PID=$(find_launcher_pid); then
        cur=$(progress_ts)
        if [ "${cur:-0}" -gt "${LAST_PROGRESS_TS:-0}" ]; then
            LAST_PROGRESS_TS=$cur
            LAST_PROGRESS_AT=$now
            HAVE_PROGRESS_SIGNAL=1
        fi
        if [ "$HAVE_PROGRESS_SIGNAL" = "1" ]; then
            idle=$((now - LAST_PROGRESS_AT))
            if [ "$idle" -gt "$HANG_TIMEOUT" ]; then
                log "HANG: launcher pid=$LAUNCHER_PID made no progress for ${idle}s (threshold ${HANG_TIMEOUT}s)"
                do_restart "hang"
                continue
            fi
        fi
        log "alive pid=$LAUNCHER_PID, latest=$(cat "$CKPT_DIR/latest_checkpointed_iteration.txt" 2>/dev/null || echo 0), idle=$((now - LAST_PROGRESS_AT))s"
    else
        if [ "$now" -lt "$LAUNCH_PENDING_UNTIL" ]; then
            log "waiting for the new launcher to appear (grace period)"
        else
            sleep 5
            if ! find_launcher_pid >/dev/null; then
                if is_complete; then
                    log "training finished; watchdog exiting"
                    exit 0
                fi
                log "launcher is gone and training is not complete"
                do_restart "launcher exited"
                continue
            fi
        fi
    fi

    if [ "${ORG_OPD_DRY_RUN:-0}" = "1" ]; then
        log "dry run: discovery OK, exiting"
        exit 0
    fi
    sleep "$POLL_INTERVAL"
done
