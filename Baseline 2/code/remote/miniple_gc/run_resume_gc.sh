#!/usr/bin/env bash
# Diagnostic only. No scored training data/metadata is modified.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
root=$PWD
py="$root/.venv/bin/python"
export OMP_NUM_THREADS=4 PYTHONUNBUFFERED=1
sha256sum -c track_a_tools/remote_source.sha256
sha256sum -c track_a_tools/gc_launchers.sha256
(cd data/track_a_50m && sha256sum -c data.sha256)
mkdir -p runs/track_a
exec 8>runs/track_a/.a5_gpu.lock
flock -n 8 || { echo 'Another launcher active' >&2; exit 1; }
out=runs/track_a/diagnostic_gc_resume
mkdir "$out" || { echo "Diagnostic already exists; preserve it and do not overwrite" >&2; exit 1; }
trap 'rc=$?; echo "exit=$rc" > "$out/exit_status"' EXIT
"$py" - "$out" <<'PY'
from pathlib import Path
import json,sys,torch
assert torch.cuda.device_count()==1 and torch.cuda.get_device_name(0).endswith('RTX 3090')
assert torch.cuda.is_bf16_supported()
p=Path(sys.argv[1])/'data'; p.mkdir()
src=Path('data/track_a_50m').resolve()
m=json.loads((src/'metadata.json').read_text())
assert not m.get('progressive_preparation')
for name in (*m['files'],m.get('tokenizer',{}).get('local_file','tokenizer.json')):
    dest=p/name
    if not dest.exists(): dest.symlink_to(src/name)
m.update(stage1_tokens=655360,decay_tokens=327680,mix_start_tokens=327680)
(p/'metadata.json').write_text(json.dumps(m,indent=2)+'\n')
PY
common=("$py" -u train.py --data-dir "$out/data" --stage1-tokens 655360 --decay-tokens 327680 --mix-start-tokens 327680 --warmup-tokens 163840 --micro-batch 20 --grad-accum 4 --seq-len 2048 --local-window 256 --grad-checkpointing --lr 6e-4 --muon-lr 8e-4 --cooldown-shape linear --weight-decay 0.1 --muon-momentum 0.95 --muon-ns-steps 5 --beta1 0.9 --beta2 0.95 --grad-clip 1.0 --device cuda --dtype bf16 --attn flash --loss-backend liger --sampled-softmax pr360 --full-softmax-at-decay --seed 1337 --mtp-weight 0.4 --mtp-final-weight 0.1 --mtp-decay-start 0.3 --mtp-decay-end 0.7 --log-interval 1 --eval-interval 0 --eval-sequences 128 --save-interval 0)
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
"$py" track_a_tools/check_a5d_run.py "$out/resumed" --reference "$out/reference" | tee "$out/audit.log"
"$py" - "$out" <<'PY' | tee -a "$out/audit.log"
import json,sys,math,torch
from pathlib import Path
p=Path(sys.argv[1])
def load(name):
    return [json.loads(l) for l in (p/name/'metrics.jsonl').read_text().splitlines()]
a,b=load('reference'),load('resumed')
assert a[0]['step']==0 and b[0]['step']==2
assert a[-1]['step']==b[-1]['step']==6
assert a[-1]['tokens']==b[-1]['tokens']==983040
assert a[-1]['auxiliary_targets']==b[-1]['auxiliary_targets']==982560
ar={r['step']:r for r in a if r['event']=='train'}
for r in b:
    if r['event']=='train':
        q=ar[r['step']]
        for k in ('candidate_min','candidate_max','stage','lr','muon_lr','mtp_weight_current','tokens','auxiliary_targets'):
            assert r[k]==q[k],(r['step'],k,r[k],q[k])
        for k in ('loss','ntp_loss','mtp_loss','grad_norm'):
            assert math.isclose(r[k],q[k],rel_tol=1e-4,abs_tol=1e-5),(r['step'],k,r[k],q[k])
va=[r['loss'] for r in a if r['event']=='validation'][-1]
vb=[r['loss'] for r in b if r['event']=='validation'][-1]
assert abs(va-vb)<=1e-4,(va,vb)
x=torch.load(p/'reference/final_l3_mix.pt',map_location='cpu',weights_only=False)
y=torch.load(p/'resumed/final_l3_mix.pt',map_location='cpu',weights_only=False)
assert x['loader_states']==y['loader_states'],'Loader/candidate state differs'
assert x['model'].keys()==y['model'].keys()
max_delta=0.; exact=True
for k,t in x['model'].items():
    u=y['model'][k]
    exact &= torch.equal(t,u)
    if t.is_floating_point():
        assert torch.isfinite(t).all() and torch.isfinite(u).all(),k
        max_delta=max(max_delta,(t-u).abs().max().item())
        assert torch.allclose(t,u,rtol=1e-4,atol=1e-5),k
    else: assert torch.equal(t,u),k
print('Final weights bitwise equal:',exact,'max abs delta:',max_delta)
print('Final validation absolute delta:',abs(va-vb))
print('Diagnostic exposures including replay:',983040+4*163840)
print('RESUME AUDIT PASS')
PY
