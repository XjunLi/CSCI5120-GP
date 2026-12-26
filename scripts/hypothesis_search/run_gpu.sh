#!/usr/bin/env bash
set -euo pipefail
umask 077
: "${WORK:?}" "${PY:?}" "${SLURM_JOB_ID:?}" "${CUDA_VISIBLE_DEVICES:?}"
cd "$(dirname "$0")/../.."
domains=${1:-optimizer,schedule,text,depth}
tables=${2:-$PWD/results/hypothesis_domains}
name=${3:-reference}
seeds=${SEEDS:-5120:5130}
run="$WORK/study/$name"
mkdir -p "$run"/{tables,logs,runs}
exec 8>"$run/compute.lock"
flock -n 8 || exit 75
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
model="$WORK/Qwen3-4B-Instruct-2507-Q4_K_M.gguf"
server="$WORK/build/bin/llama-server"
test -x "$server"
sha=3605803b982cb64aead44f6c1b2ae36e3acdb41d8e46c8a94c6533bc4c67e597
echo "$sha  $model" | sha256sum -c -
"$server" --list-devices 2>&1 | grep -i 'CUDA.*4090'
for domain in ${domains//,/ }; do
    src="$tables/$domain.json"
    dst="$run/tables/$domain.json"
    if test -f "$dst"; then cmp "$src" "$dst"; else cp "$src" "$dst"; fi
done
job="$SLURM_JOB_ID"
{
  date -Iseconds
  git rev-parse HEAD
  git -C "$WORK/src" rev-parse HEAD
  sha256sum "$model" "$server"
  nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
  "$PY" -c 'import numpy,sys;print(sys.version,numpy.__version__)'
  echo "domains=$domains seeds=$seeds"
} > "$run/logs/$job.env"
port=$("$PY" -c 'import socket; s=socket.socket();s.bind(("127.0.0.1",0));print(s.getsockname()[1])')
"$server" --host 127.0.0.1 --port "$port" --model "$model" --alias qwen3-4b --parallel 1 --ctx-size 8192 --n-gpu-layers 99 --threads 4 --threads-batch 4 --offline --no-webui --no-warmup --seed 5120 --log-verbosity 3 > "$WORK/server-$job.log" 2>&1 &
pid=$!
trap 'kill "$pid" 2>/dev/null || true; wait "$pid" 2>/dev/null || true' EXIT
for n in {1..120}; do
    if curl --noproxy 127.0.0.1 -fs "http://127.0.0.1:$port/health" >/dev/null; then break; fi
    if ! kill -0 "$pid"; then tail -20 "$WORK/server-$job.log"; exit 1; fi
    sleep 1
done
curl --noproxy 127.0.0.1 -fsS "http://127.0.0.1:$port/health"
nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits | awk -v p="$pid" '$1+0==p && $2>1500 {ok=1} END {exit !ok}'
echo "GPU ready $job $domains"
rc=0
"$PY" -B -u scripts/hypothesis_search/loop.py --out "$run/runs" --tables "$run/tables" --port "$port" --domains "$domains" --seeds "$seeds" 2>&1 | tee -a "$run/logs/$job.run" || rc=$?
"$PY" -B scripts/hypothesis_search/analysis.py "$run/runs" --tables "$run/tables" --seeds "$seeds" --out "$run/summary"
exit "$rc"
