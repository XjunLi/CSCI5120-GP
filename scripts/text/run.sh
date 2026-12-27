#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/../.."
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export PYTHONUNBUFFERED=1
unset PYTHONHOME
export PYTHONPATH="$PWD:$PWD/scripts/text"
root=runs/text-team
py="${TEXT_PYTHON:-$PWD/.venv-gpu/bin/python}"
if [[ "${1:-}" == status && $# == 1 && ! -f "$root/plan.json" ]]; then
    if [[ -f "$root/queue.log" ]]; then
        echo "计划尚未生成。请查看准备日志，检查下载进度或报错。"
        tail -n 12 "$root/queue.log"
    else
        echo "尚无默认实验。首次运行请用 bash scripts/text/run.sh auto"
    fi
    exit 0
fi
case "${1:-help}" in
  grid)
    shift
    [[ -x "$py" ]] || { echo 'Use the original checkout with its .venv-gpu environment.' >&2; exit 2; }
    exec "$py" -B -m text_lab.grid "$@"
    ;;
  auto)
    # Linux server entry point. Include setup in the five-hour wall clock.
    [[ $# -eq 1 ]] || { echo "Use setup + start for custom flags." >&2; exit 2; }
    command -v flock >/dev/null || { echo 'Install util-linux or use setup + start.' >&2; exit 2; }
    if [[ -f runs/text-team/plan.json ]]; then
        echo "Plan already exists. Use status or start --hours HOURS to resume." >&2
        exit 2
    fi
    mkdir -p runs/text-team
    (
        flock -n 9 || { echo 'The auto launcher is already running.' >&2; exit 1; }
        touch runs/text-team/queue.log
        nohup bash scripts/text/run.sh _auto </dev/null >>runs/text-team/queue.log 2>&1 &
        echo "Background PID $! • bash scripts/text/run.sh logs • bash scripts/text/run.sh status"
    ) 9>runs/text-team/auto.lock
    ;;
  _auto)
    SECONDS=0
    echo "Starting text setup at $(date -u)"
    if command -v timeout >/dev/null; then
        timeout --kill-after=30s 18000s bash scripts/text/run.sh setup
    else
        bash scripts/text/run.sh setup
    fi
    remaining=$((18000 - SECONDS))
    ((remaining > 0)) || { echo 'Setup used the time budget. Run start in the next allocation.' >&2; exit 124; }
    hours=$(.venv-gpu/bin/python -c 'import sys; print(int(sys.argv[1])/3600)' "$remaining")
    exec bash scripts/text/run.sh search --hours "$hours"
    ;;
  setup)
    shift
    export CUDA_VISIBLE_DEVICES=""
    for src in autoresearch/{train.py,prepare.py,README.md,program.md}; do
        [[ -s "$src" ]] || { echo "Missing $src. Run git submodule update --init --recursive." >&2; exit 2; }
    done
    export UV_CACHE_DIR="${UV_CACHE_DIR:-$PWD/.cache/uv}"
    if command -v uv >/dev/null 2>&1 && [[ "$(uv pip install --help)" == *--torch-backend* ]]; then
        uv_bin="$(command -v uv)"
    else
        uv_bin="$PWD/.cache/uv-tool/bin/uv"
        if [[ ! -x "$uv_bin" ]]; then
            python3 -m pip install --target "$PWD/.cache/uv-tool" 'uv==0.12.18'
        fi
    fi
    if [[ ! -x .venv-gpu/bin/python ]]; then
        "$uv_bin" venv --python 3.12 .venv-gpu
    fi
    "$uv_bin" pip install --python .venv-gpu/bin/python --torch-backend "${TORCH_BACKEND:-cu128}" -r requirements-research.txt
    .venv-gpu/bin/python -B -m unittest discover -s tests -p 'test_research*.py' -q
    .venv-gpu/bin/python -B -m unittest discover -s scripts/text/text_lab -p 'test*.py' -q
    exec .venv-gpu/bin/python -B scripts/text/text_lab/resources.py "$@"
    ;;
  logs)
    [[ -f "$root/queue.log" ]] || { echo "暂无默认实验日志。先用 bash scripts/text/run.sh auto 启动。" >&2; exit 2; }
    echo 'Ctrl+C 退出日志，后台任务继续运行。'
    exec tail -n 40 -F "$root/queue.log"
    ;;
  help|-h|--help)
    cat <<'HELP'
bash scripts/text/run.sh auto                          # Linux, setup + detached search, ~5 h total
bash scripts/text/run.sh setup [--source-dir PARQUET_DIR] [--size 7b|1.5b] [--external]
bash scripts/text/run.sh smoke                         # CPU + real proposer
bash scripts/text/run.sh start [--hours 5]             # detached team search
bash scripts/text/run.sh search [--hours 5]            # foreground
bash scripts/text/run.sh logs                                   # follow the default job, Ctrl+C to leave
bash scripts/text/run.sh status                                 # setup log or per-seed progress
bash scripts/text/run.sh show                                   # regenerate and print the report
bash scripts/text/run.sh report                                 # regenerate, print path only
bash scripts/text/run.sh grid check                             # validate previous search and data
bash scripts/text/run.sh grid start [--minutes 90]              # fresh 5 x 4 x 3 development ablation
bash scripts/text/run.sh grid {logs|status|show|pack|stop}      # manage the separate ablation
bash scripts/text/run.sh confirm --frozen              # only after team freeze
See scripts/text/README.md and "bash scripts/text/run.sh search --help".
HELP
    ;;
  *)
    [[ -x "$py" ]] || { echo 'Run bash scripts/text/run.sh setup first.' >&2; exit 2; }
    exec "$py" -B scripts/text/text_lab/queue_text.py "$@"
    ;;
esac
