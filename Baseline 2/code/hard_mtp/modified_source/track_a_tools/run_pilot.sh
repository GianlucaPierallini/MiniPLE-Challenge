#!/usr/bin/env bash
# Fresh runs only; never resume automatically or overwrite output.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
mode=${1:?Usage: bash track_a_tools/run_pilot.sh smoke|pilot A0|A1|A2|A3|A12|A123 [run_label]}
arm=${2:?Specify A0, A1, A2, A3, A12, A123}
case "$mode" in
 smoke) data=data/track_a_smoke; stage=49152; decay=32768; mix=32768; warmup=16384; eval_interval=0; eval_sequences=2;;
 pilot) data=data/track_a_10m; stage=6995968; decay=2998272; mix=4997120; warmup=32768; eval_interval=100; eval_sequences=128;;
 *) echo "Unknown mode $mode" >&2; exit 2;;
esac
case "$arm" in
 A0) shape=linear; muon=8e-4;;
 A3W8|A3W16|A3W32|A3W64)
   [[ "$mode" == pilot ]] || {
       echo "A3 warmup sweep requires pilot mode" >&2
       exit 2
   }
   steps=${arm#A3W}
   shape=linear; muon=8e-4; warmup=$((steps * 16384));;
 A3)
   [[ "$mode" == pilot ]] || {
       echo "A3 requires pilot mode" >&2
       exit 2
   }
   shape=linear; muon=8e-4; warmup=65536;;
 A1) shape=sqrt; muon=8e-4;;
 A2) shape=linear; muon=6e-4;;
 A12) shape=sqrt; muon=6e-4;;
 A123)
   [[ "$mode" == pilot ]] || {
       echo "A123 requires pilot mode" >&2
       exit 2
   }
   shape=sqrt; muon=6e-4; warmup=65536;;
 *) echo "Unknown arm $arm" >&2; exit 2;;
esac
label=${3:-${mode}_${arm}}
[[ "$label" =~ ^[a-zA-Z0-9_-]+$ ]] || { echo 'Invalid run label' >&2; exit 2; }
python_bin="${PYTHON:-$HOME/Projects/miniple-challenge/.venv/bin/python}"
[[ -x "$python_bin" ]] || { echo 'Set PYTHON to the existing environment interpreter' >&2; exit 2; }
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 TORCHINDUCTOR_COMPILE_THREADS=4 PYTHONUNBUFFERED=1
out="runs/track_a/$label"
mkdir -p runs/track_a
mkdir "$out" || { echo 'Use a new run label; no overwrite' >&2; exit 1; }
exec 9>"$out/job.lock"
flock -n 9
SECONDS=0
trap 'rc=$?; printf "%s\n" "$SECONDS" > "$out/elapsed_seconds.txt"; if (( rc != 0 )); then printf "failed (exit %s)\n" "$rc" > "$out/status"; fi' EXIT
printf '%s\n' preflight > "$out/status"
(cd "$data" && sha256sum -c data.sha256) | tee "$out/data_verification.log"
"$python_bin" train.py --data-dir "$data" --validate-data-only | tee -a "$out/data_verification.log"
cp "$data/metadata.json" "$data/data.sha256" "$data/canonical_data.sha256" "$out/"
git rev-parse HEAD > "$out/source_commit.txt"
git diff HEAD --binary > "$out/source.patch"
sha256sum train.py model.py muon.py sampled_softmax.py track_a_tools/*.py track_a_tools/run_pilot.sh > "$out/source.sha256"
"$python_bin" -m pip freeze > "$out/environment.txt"
nvidia-smi > "$out/gpu_before.txt"
extra=()
case "${GRAD_CHECKPOINTING:-0}" in
 0) ;;
 1) extra+=(--grad-checkpointing);;
 *) echo 'GRAD_CHECKPOINTING must be 0 or 1' >&2; exit 2;;
esac
cmd=("$python_bin" -u train.py --data-dir "$data" --out-dir "$out"
 --stage1-tokens "$stage" --decay-tokens "$decay" --mix-start-tokens "$mix" --warmup-tokens "$warmup"
 --micro-batch 1 --grad-accum 8 --seq-len 2048 --lr 6e-4 --muon-lr "$muon" --cooldown-shape "$shape"
 --device cuda --dtype bf16 --attn flash --loss-backend liger --sampled-softmax pr360 --full-softmax-at-decay
 --seed "${SEED:-1337}" --log-interval 1 --eval-interval "$eval_interval" --eval-sequences "$eval_sequences" --save-interval 0 "${extra[@]}")
printf '%q ' "${cmd[@]}" > "$out/command.sh"; printf '\n' >> "$out/command.sh"
printf '%s\n' training > "$out/status"
"${cmd[@]}" 2>&1 | tee "$out/train.log"
nvidia-smi > "$out/gpu_after.txt"
printf '%s\n' complete > "$out/status"
