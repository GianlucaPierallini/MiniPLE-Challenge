#!/usr/bin/env bash
# Exploratory 49,807,360-token pilot with official 20 x 2048 x 4 geometry.
# Place in track_a_tools/ of the current A4 worktree. No source modifications.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
arm=${1:?Usage: bash track_a_tools/run_geometry50_gc.sh A0|A5D3 [fresh_label]}
case "$arm" in
 A0) treatment=(--mtp-weight 0);;
 A5D3) treatment=(--mtp-weight 0.4 --mtp-final-weight 0.1 --mtp-decay-start 0.3 --mtp-decay-end 0.7);;
 *) echo "Unknown arm: $arm" >&2; exit 2;;
esac
seed=${SEED:-1337}
[[ "$seed" =~ ^[0-9]+$ ]] || { echo 'Invalid seed' >&2; exit 2; }
label=${2:-geometry50_${arm}_gc_s${seed}}
[[ "$label" =~ ^[A-Za-z0-9_-]+$ ]] || { echo 'Invalid run label' >&2; exit 2; }
resume=()
if [[ -n "${RESUME:-}" ]]; then
 [[ -n "${2:-}" && -f "$RESUME" ]] || { echo 'RESUME requires an existing checkpoint and an explicit fresh label' >&2; exit 2; }
 resume=(--resume "$RESUME")
fi
python_bin=${PYTHON:-python}
export OMP_NUM_THREADS=4 TORCHINDUCTOR_COMPILE_THREADS=4 PYTHONUNBUFFERED=1
data=data/track_a_50m
out=runs/track_a/$label
cmd=("$python_bin" -u train.py --data-dir "$data" --out-dir "$out"
 --stage1-tokens 34734080 --decay-tokens 15073280 --mix-start-tokens 24903680 --warmup-tokens 163840
 --micro-batch 20 --grad-accum 4 --seq-len 2048 --local-window 256 --grad-checkpointing
 --lr 6e-4 --muon-lr 8e-4 --cooldown-shape linear
 --device cuda --dtype bf16 --attn flash --loss-backend liger --sampled-softmax pr360 --full-softmax-at-decay
 --seed "$seed" "${treatment[@]}" --log-interval 1 --eval-interval 250 --eval-sequences 128 --save-interval 0 "${resume[@]}")
if [[ "${DRY_RUN:-0}" == 1 ]]; then
 printf '%q ' "${cmd[@]}"; printf '\n'; exit 0
fi
command -v "$python_bin" >/dev/null
sha256sum -c track_a_tools/remote_source.sha256
sha256sum -c track_a_tools/gc_launchers.sha256
# Enforce the tested A4 trainer and the same model/optimizer/verification paths.
sha256sum -c - <<'HASH'
d001e83a32feccacb410cdfde8641a770931b4f374345ab5bb86d80dc91bb5c3  train.py
0b3798553dde69f4c01d96ce711e3bb6908445eeddde6c2ef0e3998d01f7771b  model.py
59b30b668c6050721d81d5223bd8def9f25d9bf9f37ad8d8c6d807de6866fcb1  mtp_schedule.py
1e97ad21b7f2473c1d753e683c027f2f452baf9820fb54d7681c643bf16e57d8  muon.py
9035028cd44ac39a2a94bcbec9f278f4c354b4725d4271033d250c3c086cb11e  sampled_softmax.py
53fbc80c7a58d4a5777211abd736ed64be8ab0826abe17e93db44fa440c9d95d  attention_sinks.py
3ef1e57453cb3df6e7ca56380cbfb62923e6103de6e009be4d91eff8ff72da7b  track_a_tools/check_a5d_run.py
2b74a189132f1f31a10f83172aa942db70b605edc4506c3b1a3bcc881d88ab72  data/track_a_50m/data.sha256
d19146a62946e51e08253d4beebf54535a2808b8e56521908c5b9040b50d71b5  data/track_a_50m/metadata.json
c974c81dd43844e7692ace8b1874e5553e23d9bc32e6be3eba9d613ffa897378  data/track_a_50m/canonical_data.sha256
HASH
# Respect scheduler-provided CUDA_VISIBLE_DEVICES; require exactly one visible 3090.
"$python_bin" - <<'PY'
import torch
if torch.cuda.device_count() != 1:
    raise SystemExit('Expose exactly one allocated RTX 3090 before launch.')
p = torch.cuda.get_device_properties(0)
print(p.name, p.total_memory / 2**30, 'GiB', 'torch', torch.__version__)
if not p.name.endswith('RTX 3090') or p.total_memory < 22 * 2**30:
    raise SystemExit('This pilot is reserved for an RTX 3090 24 GB.')
if not torch.cuda.is_bf16_supported():
    raise SystemExit('BF16 unavailable.')
PY
mkdir -p runs/track_a
exec 8>runs/track_a/.a5_gpu.lock
flock -n 8 || { echo 'Another launcher is active' >&2; exit 1; }
mkdir "$out" || { echo 'Use a fresh label; no overwrite' >&2; exit 1; }
SECONDS=0
trap 'rc=$?; printf "%s\n" "$SECONDS" > "$out/elapsed_seconds.txt"; if (( rc != 0 )); then printf "failed (exit %s)\n" "$rc" > "$out/status"; fi' EXIT
printf '%s\n' preflight > "$out/status"
(cd "$data" && sha256sum -c data.sha256) | tee "$out/data_verification.log"
"$python_bin" train.py --data-dir "$data" --validate-data-only | tee -a "$out/data_verification.log"
cp "$data/metadata.json" "$data/data.sha256" "$data/canonical_data.sha256" "$out/"
git rev-parse HEAD > "$out/source_commit.txt"
git diff HEAD --binary > "$out/source.patch"
sha256sum train.py model.py mtp_schedule.py muon.py sampled_softmax.py attention_sinks.py track_a_tools/check_a5d_run.py "track_a_tools/run_geometry50_gc.sh" > "$out/source.sha256"
cp track_a_tools/gc_launchers.sha256 "$out/gc_launchers.sha256"
"$python_bin" -m pip freeze > "$out/environment.txt"
nvidia-smi > "$out/gpu_before.txt"
printf '%q ' "${cmd[@]}" > "$out/command.sh"; printf '\n' >> "$out/command.sh"
printf '%s\n' training > "$out/status"
"${cmd[@]}" 2>&1 | tee "$out/train.log"
nvidia-smi > "$out/gpu_after.txt"
printf '%s\n' complete > "$out/status"
"$python_bin" track_a_tools/check_a5d_run.py "$out" | tee "$out/audit.log"
