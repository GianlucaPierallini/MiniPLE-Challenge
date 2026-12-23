"""Check matched pilot geometry and exact scaled D3 schedule; no quality gate."""
import argparse,json,math
from pathlib import Path
from mtp_schedule import build_weights
p=argparse.ArgumentParser();p.add_argument('out',type=Path);p.add_argument('--single',choices=['soft_half','soft_double']);a=p.parse_args()
ref=json.loads((a.out/'reference.json').read_text());base=ref['SoftD3']['start']; hard=ref['HardIsland']['validation'][-1]['loss']; soft=ref['SoftD3']['validation'][-1]['loss']
for arm in [a.single] if a.single else ['soft_half','soft_double']:
 initial,final={'soft_half':(.2,.05),'soft_double':(.8,.2)}[arm]
 weights,desc=build_weights(initial,final,.3,.7,610)
 rows=[json.loads(l) for l in (a.out/arm/'metrics.jsonl').read_text().splitlines()];st=rows[0];end=rows[-1];ts=[r for r in rows if r['event']=='train'];vs=[r for r in rows if r['event']=='validation']
 assert st['event']=='start' and st['step']==0 and st['resume'] is None
 expected_args=dict(base['args'],mtp_weight=initial,mtp_final_weight=final)
 assert {k:v for k,v in st['args'].items() if k not in ('out_dir','data_dir')}=={k:v for k,v in expected_args.items() if k not in ('out_dir','data_dir')},'args'
 assert st['model_config']==dict(base['model_config'],mtp_weight=initial),'model config'
 assert st['schedule']==dict(base['schedule'],mtp_weight=initial,mtp_schedule=desc),'schedule'
 assert end['event']=='complete' and end['step']==610 and end['tokens']==9994240 and end['auxiliary_targets']==9989360
 assert [r['step'] for r in ts]==list(range(1,611))
 assert [r['step'] for r in vs]==[100,200,300,400,500,600,610]
 for i,r in enumerate(ts,1):
  assert all(math.isfinite(r[k]) for k in ('loss','ntp_loss','mtp_loss','weighted_mtp_loss','grad_norm','tokens_per_second','mtp_weight_current'))
  assert r['tokens']==i*16384 and r['auxiliary_targets']==i*16376 and r['auxiliary_targets_this_step']==16376
  assert math.isclose(r['mtp_weight_current'],weights[i-1],abs_tol=1e-12,rel_tol=0)
  assert abs(r['loss']-r['ntp_loss']-r['weighted_mtp_loss'])<1e-4
  assert math.isclose(r['weighted_mtp_loss'],r['mtp_loss']*weights[i-1],abs_tol=1e-5,rel_tol=1e-6)
  assert r['mtp_objective']==base['args']['mtp_objective'] and r['head_precision_policy']==base['schedule']['head_precision_policy']
  for k,v in ref['A5D3']['train_geometry'][i-1].items():
   if k!='mtp_weight_current':assert r[k]==v,(i,k,r[k],v)
  assert r['extra_teacher_ce_positions_this_step']==(16376 if i<=427 else 0)
 for r in vs:assert r['tokens']==r['step']*16384 and r['sequences']==128 and r['full_vocabulary'] and math.isfinite(r['loss']) and math.isclose(r['perplexity'],math.exp(r['loss']),rel_tol=1e-9)
 for f in ('mix_start.pt','stage1_end.pt','final_l3_mix.pt'):assert (a.out/arm/f).is_file()
 ce=vs[-1]['loss']; print(arm,'PASS','CE',ce,'PPL',vs[-1]['perplexity'],'Hard minus Soft',hard-ce,'D3 Soft minus candidate',soft-ce,'extra_teacher_ce',sum(r['extra_teacher_ce_positions_this_step'] for r in ts),'elapsed',(a.out/f'{arm}.elapsed_seconds.txt').read_text().strip())
print('A6 WEIGHT PILOT AUDIT PASS — exploratory same-seed selection, not independent confirmation')
