#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
root=$PWD
py="$root/.venv/bin/python"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=2 PYTHONUNBUFFERED=1
sha256sum -c track_a_tools/remote_source.sha256
sha256sum -c track_a_tools/gc_launchers.sha256
sha256sum -c track_a_tools/gc12.sha256
(cd data/track_a_50m && sha256sum -c data.sha256)
[[ -f runs/track_a/diagnostic_gc_resume/reference/final_l3_mix.pt ]]
[[ -f runs/track_a/diagnostic_gc_resume/data/metadata.json ]]
mkdir -p runs/track_a
exec 8>runs/track_a/.a5_gpu.lock
flock -n 8 || { echo 'Another launcher active' >&2; exit 1; }
out=runs/track_a/diagnostic_gc12
mkdir "$out" || { echo 'Diagnostic exists; preserve it' >&2; exit 1; }
trap 'rc=$?; echo "exit=$rc" > "$out/exit_status"' EXIT
cp track_a_tools/gc12.sha256 "$out/"
common=("$py" -u track_a_tools/train_gc12.py --data-dir "runs/track_a/diagnostic_gc_resume/data" --stage1-tokens 655360 --decay-tokens 327680 --mix-start-tokens 327680 --warmup-tokens 163840 --micro-batch 20 --grad-accum 4 --seq-len 2048 --local-window 256 --grad-checkpointing --lr 6e-4 --muon-lr 8e-4 --cooldown-shape linear --weight-decay 0.1 --muon-momentum 0.95 --muon-ns-steps 5 --beta1 0.9 --beta2 0.95 --grad-clip 1.0 --device cuda --dtype bf16 --attn flash --loss-backend liger --sampled-softmax pr360 --full-softmax-at-decay --seed 1337 --mtp-weight 0.4 --mtp-final-weight 0.1 --mtp-decay-start 0.3 --mtp-decay-end 0.7 --log-interval 1 --eval-interval 0 --eval-sequences 128 --save-interval 0)
run() {
  local name=$1; shift
  local dest="$out/$name"
  mkdir "$dest"
  printf '%q ' "${common[@]}" --out-dir "$dest" "$@" > "$dest/command.sh"
  printf '\n' >> "$dest/command.sh"
  "${common[@]}" --out-dir "$dest" "$@" 2>&1 | tee "$dest/train.log"
  printf 'complete\n' > "$dest/status"
}
run reference
run resumed --resume "$out/reference/mix_start.pt"
"$py" track_a_tools/check_a5d_run.py "$out/reference" "$out/resumed" 2>&1 | tee "$out/audit.log"
"$py" track_a_tools/audit_gc12.py 2>&1 | tee -a "$out/audit.log"
