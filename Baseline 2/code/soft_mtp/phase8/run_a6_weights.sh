#!/usr/bin/env bash
# Two exploratory Soft-MTP weight pilots; frozen Phase 3; no remote actions.
set -euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
lab=$(dirname "$here")
repo=${REPO:-"$HOME/Projects/miniple-track-a"}
py=${PYTHON:-"$HOME/Projects/miniple-challenge/.venv/bin/python"}
export PYTHONPATH="$lab/phase3:$lab:$repo"
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1
[[ ${CONFIRM_A6_WEIGHT_SWEEP:-0} == 1 || ${DRY_RUN:-0} == 1 ]] || { echo 'Set CONFIRM_A6_WEIGHT_SWEEP=1'; exit 2; }
[[ -x "$py" ]] || { echo 'Missing Python'; exit 2; }
(cd "$here" && sha256sum -c payload.sha256)
(cd "$lab/phase3" && sha256sum -c payload.sha256)
(cd "$lab" && sha256sum -c "$here/phase3_frozen.sha256")
(cd "$repo" && sha256sum -c "$lab/phase3/source_expected.sha256")
data="$repo/data/track_a_10m"
(cd "$data" && sha256sum -c "$here/pilot10_expected.sha256")
"$py" - "$data" "$here/reference.json" <<'PY'
import json,sys,hashlib
from pathlib import Path
meta=json.loads((Path(sys.argv[1])/'metadata.json').read_text())
f=hashlib.sha256(json.dumps(meta,sort_keys=True,separators=(',',':')).encode()).hexdigest()
ref=json.loads(Path(sys.argv[2]).read_text())
assert f==ref['A0']['start']['schedule']['data_fingerprint']==ref['A5D3']['start']['schedule']['data_fingerprint'], 'metadata differs from historical pilots'
print('Historical metadata fingerprint verified:',f)
PY
out="$lab/runs/pilot10_a6_weight_s1337_v1"
common=("$py" -u "$lab/phase3/train_a6_island.py" --data-dir "$data" --stage1-tokens 6995968 --decay-tokens 2998272 --mix-start-tokens 4997120 --warmup-tokens 32768 --micro-batch 1 --grad-accum 8 --seq-len 2048 --local-window 256 --lr 6e-4 --muon-lr 8e-4 --cooldown-shape linear --weight-decay 0.1 --muon-momentum 0.95 --muon-ns-steps 5 --beta1 0.9 --beta2 0.95 --grad-clip 1.0 --device cuda --dtype bf16 --attn flash --loss-backend liger --sampled-softmax pr360 --full-softmax-at-decay --seed 1337 --mtp-decay-start 0.3 --mtp-decay-end 0.7 --log-interval 1 --eval-interval 100 --eval-sequences 128 --save-interval 0)
# No checkpointing, as in historical seed-1337 pilots. No resume.
objective=soft_mixed_fp32_island_v1
weights() { case "$1" in soft_half) initial=0.2; final=0.05;; soft_double) initial=0.8; final=0.2;; *) return 1;; esac; }
if [[ ${DRY_RUN:-0} == 1 ]]; then
 for arm in soft_half soft_double; do weights "$arm"; printf '%q ' "${common[@]}" --out-dir "$out/$arm" --mtp-objective "$objective" --mtp-weight "$initial" --mtp-final-weight "$final"; printf '\n'; done
 exit 0
fi
"$py" -c 'import torch; assert torch.cuda.is_available() and torch.cuda.is_bf16_supported(); print(torch.__version__,torch.cuda.get_device_name(0)); free,total=torch.cuda.mem_get_info(); print("Free GiB",free/2**30); assert free>=5*2**30, "Free GPU memory below 5 GiB"'
mkdir -p "$lab/runs"
[[ $(df -Pk "$lab/runs" | awk 'NR==2 {print $4}') -ge 12582912 ]] || { echo 'Require 12 GiB free'; exit 1; }
exec 8>"$lab/runs/.a6_gpu.lock"; flock -n 8 || { echo 'Another A6 job active'; exit 1; }
# Coordinate with the old local Track A launchers too.
mkdir -p "$repo/runs/track_a"
exec 9>"$repo/runs/track_a/.a5_gpu.lock"; flock -n 9 || { echo 'Another local Track A job active'; exit 1; }
mkdir "$out" || { echo 'Output already exists; preserve it'; exit 1; }
trap 'rc=$?; echo "exit=$rc" > "$out/exit_status"' EXIT
cp "$data/metadata.json" "$here/pilot10_expected.sha256" "$here/reference.json" "$lab/phase3/source_expected.sha256" "$out/"
cp "$lab/phase3/payload.sha256" "$out/phase3_payload.sha256"
cp "$here/payload.sha256" "$out/phase8_payload.sha256"
# Record actual files, not just expected digests.
(cd "$lab" && sha256sum phase3/*.py phase8/*.py phase8/*.sh) > "$out/source_lab.sha256"
(cd "$repo" && sha256sum model.py train.py attention_sinks.py mtp_schedule.py muon.py sampled_softmax.py) > "$out/source_repo.sha256"
"$py" -m pip freeze > "$out/environment.txt"
nvidia-smi > "$out/gpu_before.txt"
"${common[@]}" --out-dir "$out/unused_validate" --mtp-objective "$objective" --mtp-weight 0.4 --mtp-final-weight 0.1 --validate-data-only | tee "$out/data_validation.log"
for arm in soft_half soft_double; do
 weights "$arm"
 cmd=("${common[@]}" --out-dir "$out/$arm" --mtp-objective "$objective" --mtp-weight "$initial" --mtp-final-weight "$final")
 printf '%q ' "${cmd[@]}" > "$out/$arm.command.sh"; printf '\n' >> "$out/$arm.command.sh"
 start=$(date +%s)
 "${cmd[@]}" 2>&1 | tee "$out/$arm.train.log"
 echo "$(( $(date +%s)-start ))" > "$out/$arm.elapsed_seconds.txt"
 "$py" "$here/audit_weights.py" "$out" --single "$arm" | tee "$out/$arm.audit.log"
done
nvidia-smi > "$out/gpu_after.txt"
"$py" "$here/audit_weights.py" "$out" | tee "$out/audit.log"
