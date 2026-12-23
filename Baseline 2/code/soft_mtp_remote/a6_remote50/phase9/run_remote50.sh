#!/usr/bin/env bash
# Separate lab, frozen Phase 3, historical GC18 geometry. Never starts automatically.
set -euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
lab=$(dirname "$here")
repo=${REPO:-/workspace/miniple-track-a}
py=${PYTHON:-$repo/.venv/bin/python}
mode=${1:-dry-run}
case "$mode" in dry-run|smoke|pilot) ;; *) echo 'Usage: run_remote50.sh dry-run|smoke|pilot'; exit 2;; esac
cd "$repo"
export PYTHONPATH="$lab/phase3:$lab:$repo" OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1
[[ -x "$py" ]] || { echo 'Missing Python'; exit 2; }
(cd "$here" && sha256sum -c payload.sha256)
(cd "$lab/phase3" && sha256sum -c payload.sha256)
sha256sum -c "$lab/phase3/source_expected.sha256"
sha256sum -c track_a_tools/remote_source.sha256
src="$repo/data/track_a_50m"
(cd "$src" && sha256sum -c "$here/pilot50_data.sha256" && sha256sum -c "$here/pilot50_metadata.sha256")
base="$repo/runs/track_a"
common=("$py" -u "$lab/phase3/train_a6_island.py" --micro-batch 20 --grad-accum 4 --seq-len 2048 --local-window 256 --grad-checkpointing --lr 6e-4 --muon-lr 8e-4 --cooldown-shape linear --weight-decay 0.1 --muon-momentum 0.95 --muon-ns-steps 5 --beta1 0.9 --beta2 0.95 --grad-clip 1.0 --device cuda --dtype bf16 --attn flash --loss-backend liger --sampled-softmax pr360 --full-softmax-at-decay --seed 1337 --mtp-decay-start 0.3 --mtp-decay-end 0.7 --log-interval 1 --save-interval 0 --warmup-tokens 163840)
weights(){ objective=hard_fp32_island_v1; initial=.8; final=.2; case "$1" in soft_double) objective=soft_mixed_fp32_island_v1;; hard_d3) initial=.4; final=.1;; hard_double) ;; *) return 1;; esac; }
if [[ "$mode" == smoke ]]; then
 out="$base/a6_geometry_smoke_gc18_s1337_v1"; data="$out/data"; arms=(hard_double soft_double); schedule=(--stage1-tokens 1146880 --decay-tokens 491520 --mix-start-tokens 819200 --eval-interval 0 --eval-sequences 8)
else
 out="$base/a6_geometry50_gc18_s1337_v1"; data="$src"; arms=(hard_double soft_double hard_d3); schedule=(--stage1-tokens 34734080 --decay-tokens 15073280 --mix-start-tokens 24903680 --eval-interval 250 --eval-sequences 128)
fi
if [[ "$mode" == dry-run ]]; then
 for arm in "${arms[@]}"; do weights "$arm"; printf '%q ' "${common[@]}" "${schedule[@]}" --data-dir "$data" --out-dir "$out/$arm" --mtp-objective "$objective" --mtp-weight "$initial" --mtp-final-weight "$final"; printf '\n'; done
 exit 0
fi
[[ ${CONFIRM_A6_REMOTE:-0} == 1 ]] || { echo 'Require CONFIRM_A6_REMOTE=1 after A5 final evaluation/backup'; exit 2; }
mkdir -p "$base"
exec 8>"$base/.a5_gpu.lock"; flock -n 8 || { echo 'Another Track A training active'; exit 1; }
final_run="$base/final_A5D3_3b_gc12_s1337"
[[ $(cat "$final_run/status") == complete && -s "$final_run/final_checkpoint.sha256" ]] || { echo 'A5 final audit/hash not completed'; exit 1; }
grep -Fq 'PASS: exact official scratch-run schedule and exposures' "$final_run/audit.log" || { echo 'A5 final budget audit missing'; exit 1; }
if [[ "$mode" == pilot ]]; then
 smoke="$base/a6_geometry_smoke_gc18_s1337_v1"
 [[ $(cat "$smoke/exit_status") == exit=0 ]] && grep -Fq 'A6 REMOTE SMOKE AUDIT PASS' "$smoke/audit.log" || { echo 'Require successful full-geometry smoke'; exit 1; }
fi
"$py" - <<'PY'
import torch
assert torch.cuda.device_count()==1 and torch.cuda.is_bf16_supported()
p=torch.cuda.get_device_properties(0);free,total=torch.cuda.mem_get_info();print(p.name,torch.__version__, 'free GiB',free/2**30)
assert p.name.endswith('RTX 3090') and total>=22*2**30 and free>=20*2**30
PY
[[ $(df -Pk "$base" | awk 'NR==2 {print $4}') -ge 20971520 ]] || { echo 'Require 20 GiB free disk'; exit 1; }
mkdir "$out" || { echo 'Preserve existing run: no overwrite or auto-resume'; exit 1; }
trap 'rc=$?; echo "exit=$rc" > "$out/exit_status"' EXIT
cp "$here/reference.json" "$here/pilot50_data.sha256" "$here/pilot50_metadata.sha256" "$here/payload.sha256" "$out/"
cp "$lab/phase3/payload.sha256" "$out/phase3_payload.sha256"
cp "$src/metadata.json" "$out/source_metadata.json"
sha256sum model.py train.py attention_sinks.py mtp_schedule.py muon.py sampled_softmax.py data_progress.py validation_reference.py > "$out/source_repo.sha256"
git rev-parse HEAD > "$out/source_commit.txt"
"$py" -m pip freeze > "$out/environment.txt"; nvidia-smi > "$out/gpu_before.txt"
if [[ "$mode" == smoke ]]; then
 A6_CUDA_TEST=1 "$py" "$lab/phase3/test_island.py" 2>&1 | tee "$out/gradient_tests.log"
 "$py" - "$src" "$data" <<'PY'
from pathlib import Path
import json,sys
src=Path(sys.argv[1]).resolve(); data=Path(sys.argv[2]); data.mkdir(); m=json.loads((src/'metadata.json').read_text());assert not m.get('progressive_preparation')
for name in (*m['files'],m.get('tokenizer',{}).get('local_file','tokenizer.json')):
 (data/name).symlink_to(src/name)
m.update(stage1_tokens=1146880,decay_tokens=491520,mix_start_tokens=819200)
(data/'metadata.json').write_text(json.dumps(m,indent=2)+'\n')
PY
fi
"$py" "$lab/phase3/train_a6_island.py" --data-dir "$data" --out-dir "$out/unused_validate" --validate-data-only --mtp-objective hard_fp32_island_v1 | tee "$out/data_validation.log"
for arm in "${arms[@]}"; do
 weights "$arm"
 cmd=("${common[@]}" "${schedule[@]}" --data-dir "$data" --out-dir "$out/$arm" --mtp-objective "$objective" --mtp-weight "$initial" --mtp-final-weight "$final")
 printf '%q ' "${cmd[@]}" > "$out/$arm.command.sh"; printf '\n' >> "$out/$arm.command.sh"
 start=$(date +%s); "${cmd[@]}" 2>&1 | tee "$out/$arm.train.log"
 echo "$(( $(date +%s)-start ))" > "$out/$arm.elapsed_seconds.txt"
 "$py" "$here/audit_remote50.py" "$out" --mode "$mode" --single "$arm" | tee "$out/$arm.audit.log"
done
"$py" "$here/audit_remote50.py" "$out" --mode "$mode" | tee "$out/audit.log"
nvidia-smi > "$out/gpu_after.txt"
