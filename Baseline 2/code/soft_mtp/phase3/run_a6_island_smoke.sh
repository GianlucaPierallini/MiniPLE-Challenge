#!/usr/bin/env bash
# LOCAL WSL diagnostic only; not a scored run. Preserve existing source/data.
set -euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
lab=$(dirname "$here")
repo=${REPO:-"$HOME/Projects/miniple-track-a"}
py=${PYTHON:-"$HOME/Projects/miniple-challenge/.venv/bin/python"}
export PYTHONPATH="$here:$lab:$repo"
[[ ${CONFIRM_A6_SMOKE:-0} == 1 ]] || { echo "Set CONFIRM_A6_SMOKE=1 after reviewing gradient checks" >&2; exit 1; }
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONUNBUFFERED=1
(cd "$repo" && sha256sum -c "$here/source_expected.sha256")
(cd "$here" && sha256sum -c payload.sha256)
[[ -x "$py" ]] || { echo "Missing local Python: $py" >&2; exit 1; }
"$py" -c 'import torch; assert torch.cuda.is_available() and torch.cuda.is_bf16_supported(); print(torch.__version__, torch.cuda.get_device_name(0))'
# Require the tiny GPU gradient checks to pass before full-size smoke.
A6_CUDA_TEST=1 "$py" "$here/test_island.py"
src="$repo/data/track_a_50m"
(cd "$src" && sha256sum -c data.sha256)
mkdir -p "$lab/runs"
free_kib=$(df -Pk "$lab/runs" | awk 'NR==2 {print $4}')
[[ $free_kib -ge 12582912 ]] || { echo "Require 12 GiB free for diagnostic checkpoints" >&2; exit 1; }
exec 8>"$lab/runs/.a6_gpu.lock"
flock -n 8 || { echo 'A6 local launcher already active' >&2; exit 1; }
out="$lab/runs/diagnostic_a6_island_v1"
mkdir "$out" || { echo 'Diagnostic exists; preserve it' >&2; exit 1; }
trap 'rc=$?; echo "exit=$rc" > "$out/exit_status"' EXIT
"$py" - "$src" "$out" <<'PY'
from pathlib import Path
import json,sys
src=Path(sys.argv[1]).resolve();out=Path(sys.argv[2])
m=json.loads((src/'metadata.json').read_text())
assert not m.get('progressive_preparation')
p=out/'data';p.mkdir()
for name in (*m['files'],m.get('tokenizer',{}).get('local_file','tokenizer.json')):
    dest=p/name
    if not dest.exists():dest.symlink_to(src/name)
m.update(stage1_tokens=2048,decay_tokens=1024,mix_start_tokens=1024)
(p/'metadata.json').write_text(json.dumps(m,indent=2)+'\n')
PY
common=("$py" -u "$here/train_a6_island.py" --data-dir "$out/data" --stage1-tokens 2048 --decay-tokens 1024 --mix-start-tokens 1024 --warmup-tokens 512 --micro-batch 1 --grad-accum 4 --seq-len 128 --local-window 256 --grad-checkpointing --lr 6e-4 --muon-lr 8e-4 --cooldown-shape linear --weight-decay 0.1 --muon-momentum 0.95 --muon-ns-steps 5 --beta1 0.9 --beta2 0.95 --grad-clip 1.0 --device cuda --dtype bf16 --attn flash --loss-backend liger --sampled-softmax pr360 --full-softmax-at-decay --seed 1337 --mtp-weight 0.4 --mtp-final-weight 0.1 --mtp-decay-start 0.3 --mtp-decay-end 0.7 --log-interval 1 --eval-interval 0 --eval-sequences 8 --save-interval 0)
# Logs live outside the fresh output directories to satisfy the trainer guard.
for objective in hard_fp32_island_v1 soft_mixed_fp32_island_v1; do
    printf '%q ' "${common[@]}" --out-dir "$out/$objective" --mtp-objective "$objective" > "$out/$objective.command.sh"
    printf '\n' >> "$out/$objective.command.sh"
    "${common[@]}" --out-dir "$out/$objective" --mtp-objective "$objective" 2>&1 | tee "$out/$objective.train.log"
done
"$py" - "$out" <<'PY' | tee "$out/audit.log"
from pathlib import Path
import json,sys,math
p=Path(sys.argv[1]);runs={}
for name in ('hard_fp32_island_v1','soft_mixed_fp32_island_v1'):
    rows=[json.loads(l) for l in (p/name/'metrics.jsonl').read_text().splitlines()]
    ts=[r for r in rows if r['event']=='train']; vs=[r for r in rows if r['event']=='validation']
    assert rows[0]['event']=='start' and rows[0]['step']==0 and rows[0]['resume'] is None
    assert rows[0]['schedule']['mtp_objective']==name
    assert rows[0]['schedule']['head_precision_policy']=='fp32_head_ce_no_tf32_v1'
    assert rows[-1]['event']=='complete' and rows[-1]['tokens']==3072 and rows[-1]['auxiliary_targets']==3048
    assert [r['step'] for r in ts]==list(range(1,7))
    assert all(math.isfinite(r[k]) for r in ts for k in ('loss','ntp_loss','mtp_loss','grad_norm'))
    assert all(abs(r['loss']-r['ntp_loss']-r['weighted_mtp_loss'])<1e-4 for r in ts)
    assert all(r['mtp_objective']==name and r['head_precision_policy']=='fp32_head_ce_no_tf32_v1' for r in ts)
    assert all(r['candidate_max']<32768 for r in ts[:4]) and all(r['candidate_min']==32768 for r in ts[4:])
    extra=sum(r['extra_teacher_ce_positions_this_step'] for r in ts)
    assert extra==(2032 if name=='soft_mixed_fp32_island_v1' else 0)
    assert len(vs)==1 and math.isfinite(vs[0]['loss'])
    print(name,'updates',len(ts),'ordinary',rows[-1]['tokens'],'auxiliary',rows[-1]['auxiliary_targets'],'extra_teacher_ce',extra,'diagnostic CE',vs[-1]['loss'])
    runs[name]=ts
for a,b in zip(runs['hard_fp32_island_v1'],runs['soft_mixed_fp32_island_v1']):
    for key in ('stage','tokens','candidate_min','candidate_max','mtp_weight_current','lr','auxiliary_targets'):
        assert a[key]==b[key],(key,a[key],b[key])
print('A6 SMOKE FUNCTIONAL PASS (not a quality result or resume audit)')
PY
