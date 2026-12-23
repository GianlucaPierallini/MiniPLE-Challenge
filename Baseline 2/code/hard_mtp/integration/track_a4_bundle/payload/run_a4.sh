#!/usr/bin/env bash
# A4 / A4A5 screening; fresh output only.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
mode=${1:?Usage: bash track_a_tools/run_a4.sh smoke|pilot|pilot50 ARM [run_label]}
arm=${2:?Specify A0, A5D3, A4W384, A4W512, A4A5D3W384, A4A5D3W512}
case "$mode" in
 smoke) data=data/track_a_smoke; stage=49152; decay=32768; mix=32768; warmup=16384; eval_interval=0; eval_sequences=2;;
 pilot) data=data/track_a_10m; stage=6995968; decay=2998272; mix=4997120; warmup=32768; eval_interval=100; eval_sequences=128;;
 pilot50) data=data/track_a_50m; stage=34979840; decay=14991360; mix=24985600; warmup=163840; eval_interval=500; eval_sequences=128;;
 *) echo "Unknown mode $mode" >&2; exit 2;;
esac
dynamic=(); local_window=256
case "$arm" in
 A0) mtp=0;;
 A5D3) mtp=0.4; dynamic=(--mtp-final-weight 0.1);;
 A4W384) mtp=0; local_window=384;;
 A4W512) mtp=0; local_window=512;;
 A4A5D3W384) mtp=0.4; local_window=384; dynamic=(--mtp-final-weight 0.1);;
 A4A5D3W512) mtp=0.4; local_window=512; dynamic=(--mtp-final-weight 0.1);;
 *) echo "Unknown arm $arm" >&2; exit 2;;
esac
if (( ${#dynamic[@]} )); then
 dynamic+=(--mtp-decay-start 0.3 --mtp-decay-end 0.7)
fi
shape=linear; muon=8e-4
seed=${SEED:-1337}
[[ "$seed" =~ ^[0-9]+$ ]] || { echo 'Invalid SEED' >&2; exit 2; }
[[ -z "${RESUME:-}" ]] || { echo 'A4 launcher requires fresh training; unset RESUME' >&2; exit 2; }
label=${3:-${mode}_${arm}_a4_s${seed}}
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
flock -n 8 || { echo "Another A5/A4 launcher is active" >&2; exit 1; }
SECONDS=0
trap 'rc=$?; printf "%s\n" "$SECONDS" > "$out/elapsed_seconds.txt"; if (( rc != 0 )); then printf "failed (exit %s)\n" "$rc" > "$out/status"; fi' EXIT
printf '%s\n' preflight > "$out/status"
(cd "$data" && sha256sum -c data.sha256) | tee "$out/data_verification.log"
"$python_bin" train.py --data-dir "$data" --validate-data-only | tee -a "$out/data_verification.log"
cp "$data/metadata.json" "$data/data.sha256" "$data/canonical_data.sha256" "$out/"
git rev-parse HEAD > "$out/source_commit.txt"
git diff HEAD --binary > "$out/source.patch"
sha256sum train.py model.py mtp_schedule.py muon.py sampled_softmax.py attention_sinks.py track_a_tools/*.py track_a_tools/run_a5d.sh track_a_tools/run_a4.sh tests/test_mtp.py tests/test_mtp_dynamic.py tests/test_local_window.py > "$out/source.sha256"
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
 --micro-batch 1 --grad-accum 8 --seq-len 2048 --local-window "$local_window" --lr 6e-4 --muon-lr "$muon" --cooldown-shape "$shape"
 --device cuda --dtype bf16 --attn flash --loss-backend liger --sampled-softmax pr360 --full-softmax-at-decay
 --seed "$seed" --mtp-weight "$mtp" "${dynamic[@]}" --log-interval 1 --eval-interval "$eval_interval" --eval-sequences "$eval_sequences" --save-interval 0 "${extra[@]}")
printf '%q ' "${cmd[@]}" > "$out/command.sh"; printf '\n' >> "$out/command.sh"
printf '%s\n' training > "$out/status"
"${cmd[@]}" 2>&1 | tee "$out/train.log"
nvidia-smi > "$out/gpu_after.txt"
printf '%s\n' complete > "$out/status"
