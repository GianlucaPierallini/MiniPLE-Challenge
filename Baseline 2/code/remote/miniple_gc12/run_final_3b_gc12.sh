#!/usr/bin/env bash
# A5-D3, frozen recipe, fresh run only. Do not launch until geometry and resume tests reviewed.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
root=$PWD
python_bin=${PYTHON:-python}
label=${1:-final_A5D3_3b_gc12_s1337}
[[ "$label" =~ ^[A-Za-z0-9_-]+$ ]] || { echo 'Invalid label' >&2; exit 2; }
[[ "${SEED:-1337}" == 1337 && -z "${RESUME:-}" ]] || { echo 'Frozen fresh-run recipe: seed 1337, no resume, gradient checkpointing enabled' >&2; exit 2; }
data=data/ultrafineweb_3b
out=runs/track_a/$label
export OMP_NUM_THREADS=4 TORCHINDUCTOR_COMPILE_THREADS=4 PYTHONUNBUFFERED=1
cmd=("$python_bin" -u track_a_tools/train_gc12.py --data-dir "$data" --out-dir "$out"
 --stage1-tokens 2100000000 --decay-tokens 900000000 --mix-start-tokens 1500000000 --warmup-tokens 10000000
 --micro-batch 20 --grad-accum 4 --seq-len 2048 --local-window 256 --grad-checkpointing
 --lr 6e-4 --muon-lr 8e-4 --cooldown-shape linear --weight-decay 0.1 --muon-momentum 0.95 --muon-ns-steps 5 --beta1 0.9 --beta2 0.95 --grad-clip 1.0
 --device cuda --dtype bf16 --attn flash --loss-backend liger --sampled-softmax pr360 --full-softmax-at-decay
 --seed 1337 --mtp-weight 0.4 --mtp-final-weight 0.1 --mtp-decay-start 0.3 --mtp-decay-end 0.7
 --log-interval 1 --eval-interval 250 --eval-sequences 128 --save-interval 250)
if [[ "${DRY_RUN:-0}" == 1 ]]; then printf '%q ' "${cmd[@]}"; printf '\n'; exit 0; fi
[[ "${CONFIRM_3B:-0}" == 1 ]] || { echo 'Review geometry and CUDA resume tests first. Explicit CONFIRM_3B=1 required.' >&2; exit 2; }
[[ "$(git rev-parse HEAD)" == ab78ea34b49edc000e8dc05128857ce6b036c721 ]] || { echo 'Wrong base revision' >&2; exit 2; }
sha256sum -c track_a_tools/remote_source.sha256
sha256sum -c track_a_tools/gc_launchers.sha256
sha256sum -c track_a_tools/gc12.sha256
"$python_bin" - <<'PY'
import sys, importlib.metadata as m, torch
assert sys.version_info[:2] == (3,12), sys.version
for name,version in [('torch','2.8.0+cu128'),('flash-attn','2.8.3.post1'),('liger-kernel','0.8.4'),('datasets','5.0.1')]:
    assert m.version(name)==version,(name,m.version(name),version)
assert torch.cuda.device_count()==1, 'Expose exactly one allocated GPU'
p=torch.cuda.get_device_properties(0)
assert p.name.endswith('RTX 3090') and p.total_memory>=22*2**30 and torch.cuda.is_bf16_supported(),p
print(p, torch.version.cuda)
PY
# Require both completed, fresh, same-geometry pilots; their scientific review is manual.
# Preserve failed strict GC18 audit; acknowledge the documented non-bitwise behavior explicitly.
[[ "${ACK_NONBITWISE_RESUME:-0}" == 1 ]] || { echo 'Manual review required: ACK_NONBITWISE_RESUME=1; not a strict numerical PASS' >&2; exit 2; }
[[ "$(cat runs/track_a/diagnostic_gc_resume/exit_status)" == exit=1 ]] || { echo 'Unexpected original strict audit status' >&2; exit 2; }
[[ "$(cat runs/track_a/diagnostic_gc12/exit_status)" == exit=0 ]] || { echo 'Missing GC12 functional audit' >&2; exit 2; }
grep -Fxq 'GC12 FUNCTIONAL AUDIT COMPLETE — numerical differences reported; manual review required' runs/track_a/diagnostic_gc12/audit.log
cmp track_a_tools/gc12.sha256 runs/track_a/diagnostic_gc12/gc12.sha256
"$python_bin" track_a_tools/check_a5d_run.py runs/track_a/diagnostic_gc12/reference runs/track_a/diagnostic_gc12/resumed

"$python_bin" track_a_tools/check_a5d_run.py runs/track_a/geometry50_A0_gc_s1337 runs/track_a/geometry50_A5D3_gc_s1337
"$python_bin" - <<'PY'
import json,pathlib
for arm,weight,final in [('A0',0,None),('A5D3',.4,.1)]:
    p=pathlib.Path('runs/track_a')/f'geometry50_{arm}_gc_s1337'/'metrics.jsonl'
    r=json.loads(p.open().readline()); a=r['args']; s=r['schedule']
    assert r['step']==0 and r['resume'] is None
    assert s['total_steps']==304 and s['total_scheduled_tokens']==49807360
    for k,v in dict(seed=1337,micro_batch=20,grad_accum=4,seq_len=2048,local_window=256,mtp_weight=weight,mtp_final_weight=final,compile=False,grad_checkpointing=True,attn='flash',loss_backend='liger',dtype='bf16').items():
        assert a[k]==v,(arm,k,a[k],v)
PY
mkdir -p runs/track_a
exec 8>runs/track_a/.a5_gpu.lock
flock -n 8 || { echo 'Another launcher active' >&2; exit 1; }
mkdir "$out" || { echo 'Use a fresh label; no overwrite' >&2; exit 1; }
SECONDS=0
trap 'rc=$?; printf "%s\n" "$SECONDS" > "$out/elapsed_seconds.txt"; if (( rc != 0 )); then printf "failed (exit %s)\n" "$rc" > "$out/status"; fi' EXIT
printf '%s\n' preflight > "$out/status"
(cd "$data" && sha256sum -c "$root/track_a_tools/canonical_transfer.sha256") | tee "$out/data_verification.log"
"$python_bin" train.py --data-dir "$data" --validate-data-only | tee -a "$out/data_verification.log"
cp "$data/metadata.json" track_a_tools/canonical_transfer.sha256 "$out/"
git rev-parse HEAD > "$out/source_commit.txt"
git diff HEAD --binary > "$out/source.patch"
cat track_a_tools/remote_source.sha256 track_a_tools/gc_launchers.sha256 track_a_tools/gc12.sha256 > "$out/source.sha256"
cp track_a_tools/train_gc12.py track_a_tools/run_final_3b_gc12.sh "$out/"
cp runs/track_a/diagnostic_gc_resume/audit.log "$out/original_strict_resume_audit.log"
cp runs/track_a/diagnostic_gc_resume/exit_status "$out/original_strict_resume_exit_status"
cp runs/track_a/diagnostic_gc12/audit.log "$out/gc12_functional_audit.log"
cp track_a_tools/gc12_evidence/* "$out/"
printf '%s\n' 'GC12: manual acceptance of non-bitwise resume; original strict audit remains FAIL. Fresh uninterrupted training required. Any interruption must be reviewed for physical exposure accounting.' > "$out/execution_policy.txt"
"$python_bin" -m pip freeze > "$out/environment.txt"
nvidia-smi > "$out/gpu_before.txt"
nvidia-smi -q > "$out/gpu_details_before.txt"
printf '%q ' "${cmd[@]}" > "$out/command.sh"; printf '\n' >> "$out/command.sh"
printf '%s\n' training > "$out/status"
"${cmd[@]}" 2>&1 | tee "$out/train.log"
nvidia-smi > "$out/gpu_after.txt"
printf '%s\n' complete > "$out/status"
"$python_bin" track_a_tools/check_a5d_run.py "$out" | tee "$out/audit.log"
"$python_bin" - "$out" <<'PY' | tee -a "$out/audit.log"
import sys,json,pathlib
p=pathlib.Path(sys.argv[1]); rows=[json.loads(l) for l in (p/'metrics.jsonl').read_text().splitlines() if l.strip()]; s=rows[0]['schedule']; e=rows[-1]
assert rows[0]['step']==0 and rows[0]['resume'] is None
assert rows[0]['args']['gc_policy']=='gc12_bypass_0_3_6_9_12_15_v1'
assert rows[0]['args']['gc_bypass_indices']==[0,3,6,9,12,15]
for k,v in dict(total_steps=18310,tokens_per_step=163840,stage1_steps=12817,decay_steps=5493,mix_start_steps=9155,warmup_steps=62,total_scheduled_tokens=2999910400,total_auxiliary_targets=2998445600).items():
    assert s[k]==v,(k,s[k],v)
assert e['tokens']==2999910400 and e['auxiliary_targets']==2998445600
assert s['decay_required_tokens']=={'stage1_l2.bin':1499955200,'decay_l2.bin':899973120,'decay_l3_qa.bin':299991040,'decay_l3_style.bin':299991040}
print('PASS: exact official scratch-run schedule and exposures (uninterrupted log)')
PY
sha256sum "$out/final_l3_mix.pt" > "$out/final_checkpoint.sha256"
