"""Audit fresh 10M quality runs, not a determinism proof."""
import argparse,json,math,statistics
from pathlib import Path
H='hard_fp32_island_v1';S='soft_mixed_fp32_island_v1'; POLICY='fp32_head_ce_no_tf32_v1'
p=argparse.ArgumentParser();p.add_argument('out',type=Path);p.add_argument('--single',choices=[H,S]);a=p.parse_args()
ref=json.loads((a.out/'historical_reference.json').read_text());base=ref['A5D3']['start']; runs={}
for name in [a.single] if a.single else [H,S]:
 rows=[json.loads(l) for l in (a.out/name/'metrics.jsonl').read_text().splitlines()]; st=rows[0];end=rows[-1];ts=[r for r in rows if r['event']=='train'];vs=[r for r in rows if r['event']=='validation']
 assert st['event']=='start' and st['step']==0 and st['resume'] is None
 assert st['model_config']==base['model_config'], 'model config mismatch'
 assert {k:v for k,v in st['schedule'].items() if k not in ('mtp_objective','head_precision_policy')}==base['schedule'], 'schedule mismatch'
 for k,v in base['args'].items():
  if k not in ('data_dir','out_dir'): assert st['args'][k]==v,(k,st['args'][k],v)
 assert st['schedule']['mtp_objective']==name and st['schedule']['head_precision_policy']==POLICY
 assert end['event']=='complete' and end['step']==610 and end['tokens']==9994240 and end['auxiliary_targets']==9989360
 assert [r['step'] for r in ts]==list(range(1,611))
 assert [r['step'] for r in vs]==[100,200,300,400,500,600,610]
 extra=0
 for i,r in enumerate(ts,1):
  assert all(math.isfinite(r[k]) for k in ('loss','ntp_loss','mtp_loss','weighted_mtp_loss','grad_norm','tokens_per_second','mtp_weight_current'))
  assert r['tokens']==i*16384 and r['auxiliary_targets']==i*16376 and r['auxiliary_targets_this_step']==16376
  assert 0.1-1e-8<=r['mtp_weight_current']<=0.4+1e-8
  assert abs(r['loss']-r['ntp_loss']-r['weighted_mtp_loss'])<1e-4
  assert r['mtp_objective']==name and r['head_precision_policy']==POLICY
  old=ref['A5D3']['train_geometry'][i-1]
  for k,v in old.items(): assert r[k]==v,(i,k,r[k],v)
  x=r['extra_teacher_ce_positions_this_step']; assert x==(16376 if name==S and i<=427 else 0),(i,x)
  extra+=x
 assert extra==(427*16376 if name==S else 0)
 for r in vs: assert r['tokens']==r['step']*16384 and r['sequences']==128 and r['full_vocabulary'] and math.isfinite(r['loss']) and math.isclose(r['perplexity'],math.exp(r['loss']),rel_tol=1e-9)
 for f in ('mix_start.pt','stage1_end.pt','final_l3_mix.pt'): assert (a.out/name/f).is_file()
 print(name,'PASS', 'ordinary',end['tokens'],'auxiliary',end['auxiliary_targets'],'extra_teacher_ce',extra,'CE',vs[-1]['loss'],'PPL',vs[-1]['perplexity'],'peak GiB',max(r['peak_allocated_bytes'] for r in ts)/2**30,'elapsed', (a.out/f'{name}.elapsed_seconds.txt').read_text().strip())
 runs[name]=(ts,vs)
if not a.single:
 for x,y in zip(runs[H][0],runs[S][0]):
  for k in ('step','stage','tokens','candidate_min','candidate_max','lr','muon_lr','mtp_weight_current','auxiliary_targets'): assert x[k]==y[k],k
 for name in ('A0','A5D3'): print('historical',name,ref[name]['validation'][-1]['loss'],ref[name]['validation'][-1]['perplexity'])
 h=runs[H][1][-1]['loss'];s=runs[S][1][-1]['loss']; print('Hard minus Soft CE:',h-s,'relative PPL reduction:',-math.expm1(s-h)); print('A6 PILOT10 PAIR AUDIT PASS — single seed, not proof of quality generalization')
