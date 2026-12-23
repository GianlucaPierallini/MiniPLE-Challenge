#!/usr/bin/env bash
# Dynamic MTP screening, fresh output only; optional explicit smoke resume.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
mode=${1:?Usage: bash track_a_tools/run_a5d.sh smoke|pilot|pilot50 ARM [run_label]}
arm=${2:?Specify A0, A3, A5L010, A5L020, A5D1/2/3, A35L020 or A35D1/2/3}
case "$mode" in
 smoke) data=data/track_a_smoke; stage=49152; decay=32768; mix=32768; warmup=16384; eval_interval=0; eval_sequences=2;;
 pilot) data=data/track_a_10m; stage=6995968; decay=2998272; mix=4997120; warmup=32768; eval_interval=100; eval_sequences=128;;
 pilot50) data=data/track_a_50m; stage=34979840; decay=14991360; mix=24985600; warmup=163840; eval_interval=500; eval_sequences=128;;
 *) echo "Unknown mode $mode" >&2; exit 2;;
esac
dynamic=()
case "$arm" in
 A0|A3) mtp=0;;
 A5L010) mtp=0.1;;
 A5L020|A35L020) mtp=0.2;;
 A5D1|A35D1) mtp=0.2; dynamic=(--mtp-final-weight 0.1);;
 A5D2|A35D2) mtp=0.2; dynamic=(--mtp-final-weight 0);;
 A5D3|A35D3) mtp=0.4; dynamic=(--mtp-final-weight 0.1);;
 *) echo "Unknown arm $arm" >&2; exit 2;;
esac
case "$arm" in
 A3|A35*)
   [[ "$mode" == pilot ]] || { echo 'W4 variants require pilot mode' >&2; exit 2; }
   warmup=65536;;
esac
if (( ${#dynamic[@]} )); then
 dynamic+=(--mtp-decay-start 0.3 --mtp-decay-end 0.7)
fi
shape=linear; muon=8e-4
seed=${SEED:-1337}
[[ "$seed" =~ ^[0-9]+$ ]] || { echo 'Invalid SEED' >&2; exit 2; }
# Only this isolated smoke launcher accepts an explicit recovery checkpoint.
resume=()
if [[ -n "${RESUME:-}" ]]; then
 [[ "$mode" == smoke && -n "${3:-}" && -f "$RESUME" ]] || { echo 'RESUME requires smoke mode, explicit fresh label and existing checkpoint' >&2; exit 2; }
 resume=(--resume "$RESUME")
fi
label=${3:-${mode}_${arm}_dyn_s${seed}}
[[ "$label" =~ ^[a-zA-Z0-9_-]+$ ]] || { echo 'Invalid run label' >&2; exit 2; }
python_bin="${PYTHON:-$HOME/Projects/miniple-challenge/.venv/bin/python}"
[[ -x "$python_bin" ]] || { echo 'Set PYTHON to the existing environment interpreter' >&2; exit 2; }
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 TORCHINDUCTOR_COMPILE_THREADS=4 PYTHONUNBUFFERED=1
out="runs/track_a/$label"
mkdir -p runs/track_a
mkdir "$out" || { echo 'Use a new run label; no overwrite' >&2; exit 1; }
exec 9>"$out/job.lock"
flock -n 9
exec 8>runs/track_a/.a5_gpu.lock
flock -n 8 || { echo "Another A5 launcher is active" >&2; exit 1; }
SECONDS=0
trap 'rc=$?; printf "%s\n" "$SECONDS" > "$out/elapsed_seconds.txt"; if (( rc != 0 )); then printf "failed (exit %s)\n" "$rc" > "$out/status"; fi' EXIT
printf '%s\n' preflight > "$out/status"
(cd "$data" && sha256sum -c data.sha256) | tee "$out/data_verification.log"
"$python_bin" train.py --data-dir "$data" --validate-data-only | tee -a "$out/data_verification.log"
cp "$data/metadata.json" "$data/data.sha256" "$data/canonical_data.sha256" "$out/"
git rev-parse HEAD > "$out/source_commit.txt"
git diff HEAD --binary > "$out/source.patch"
sha256sum train.py model.py mtp_schedule.py muon.py sampled_softmax.py attention_sinks.py track_a_tools/*.py track_a_tools/run_a5d.sh tests/test_mtp.py tests/test_mtp_dynamic.py > "$out/source.sha256"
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
 --seed "$seed" --mtp-weight "$mtp" "${dynamic[@]}" --log-interval 1 --eval-interval "$eval_interval" --eval-sequences "$eval_sequences" --save-interval 0 "${extra[@]}" "${resume[@]}")
printf '%q ' "${cmd[@]}" > "$out/command.sh"; printf '\n' >> "$out/command.sh"
printf '%s\n' training > "$out/status"
"${cmd[@]}" 2>&1 | tee "$out/train.log"
nvidia-smi > "$out/gpu_after.txt"
printf '%s\n' complete > "$out/status"
