#!/usr/bin/env bash
set -euo pipefail
umask 077
root="${EXPAND_ROOT:?Set EXPAND_ROOT to the private training workspace}"
checkout="${1:-${EXPAND_CHECKOUT:-$(dirname "$0")/../..}}"
domain="${2:-${EXPAND_DOMAIN:-all}}"
base="${EXPAND_STATE:-$root/hypothesis-expand-v1}"
out="${3:-${EXPAND_OUT:-$base/tables}}"
py="${EXPAND_PYTHON:-$root/venv/bin/python}"
data="${EXPAND_DATA:-$root/project/data}"
auto="228791fb499afffb54b46200aca536f79142f117"
: "${SLURM_JOB_ID:?Submit on a 4090 node through Slurm}"
: "${CUDA_VISIBLE_DEVICES:?No GPU assigned}"
[[ "$CUDA_VISIBLE_DEVICES" != *,* && -O "$root" && ! -L "$root" && -d "$root" ]]
[[ "$(stat -c %a "$root")" == 700 && -x "$py" && -s "$data/research-team/manifest.json" ]]
case "$domain" in
  all) domains=(depth4090 blocks text4090) ;;
  depth4090|blocks|text4090) domains=("$domain") ;;
  *) echo "Expected depth4090, blocks, text4090 or all" >&2; exit 2 ;;
esac
checkout=$(realpath "$checkout")
driver="$checkout/scripts/hypothesis_search/expand.py"
test -s "$driver"
export HOME="$root/home" TMPDIR="$root/tmp" XDG_CACHE_HOME="$root/cache"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONUTF8=1 PYTHONDONTWRITEBYTECODE=1 GIT_TERMINAL_PROMPT=0
unset PYTHONPATH
mkdir -p "$base" "$out" "$HOME" "$TMPDIR" "$XDG_CACHE_HOME"
base=$(realpath "$base")
out=$(realpath "$out")
data=$(realpath "$data")
[[ "$base" == "$(realpath "$root")/"* && -O "$base" && -O "$out" ]]
test "$(df -kP "$base" | awk 'NR==2{print $4}')" -gt 4000000
git_source="https://github.com/XjunLi/CSCI5120-GP.git"
upstream_source="https://github.com/karpathy/autoresearch.git"

materialize() {
  local path=$1 source=$2 rev=$3
  if ! test -d "$path/.git"; then
    git init --quiet "$path"
  fi
  if ! git -C "$path" rev-parse --verify HEAD >/dev/null 2>&1; then
    git -C "$path" fetch -q --no-tags --depth=1 "$source" "$rev"
    git -C "$path" checkout --quiet --detach "$rev"
  fi
  test "$(git -C "$path" rev-parse HEAD)" = "$rev"
}

run_domain() (
  local name=$1 dir="$base/$1" rev repo src upsrc
  mkdir -p "$dir"
  exec 8>"$dir/worker.lock"
  flock -n 8 || { echo "Worker already running in $dir" >&2; exit 75; }
  repo="$dir/checkout"
  if [[ "$name" == depth4090 ]]; then
    rev=17bd23f0ec57379decce0160f5c2c86d4f4c139b
  else
    rev=666d2d7d6d70aa3ea9ab83502498ba583a74ab33
  fi
  src="$git_source"
  if git -C "$checkout" cat-file -e "$rev^{commit}" 2>/dev/null; then src="$checkout"; fi
  upsrc="$upstream_source"
  for local_up in "$root/project/autoresearch" "$checkout/autoresearch"; do
    if [[ -e "$local_up/.git" ]] && git -C "$local_up" cat-file -e "$auto^{commit}" 2>/dev/null; then
      upsrc="$local_up"
      break
    fi
  done
  materialize "$repo" "$src" "$rev"
  materialize "$repo/autoresearch" "$upsrc" "$auto"
  cd "$repo"
  test -z "$(git status --porcelain -- research.py program.md agents lab autoresearch)"
  if ! test -e data; then ln -sT "$data" data; fi
  [[ -L data && "$(realpath data)" == "$data" ]]
  echo "$(date -Iseconds) $SLURM_JOB_ID $(hostname -s) $name $rev"
  # Keep the driver outside the frozen trainer's counted source tree.
  "$py" -B -u "$driver" "$name" "$dir" "$out" --max-new "${EXPAND_MAX_NEW:-0}"
)
for name in "${domains[@]}"; do
  run_domain "$name" > >(tee -a "$base/$name-$SLURM_JOB_ID.log") 2>&1
done
