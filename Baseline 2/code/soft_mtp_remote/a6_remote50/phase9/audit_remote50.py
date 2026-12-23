"""Audit fresh, matched A6 runs; quality is reported, not used as a validity gate."""
import argparse,json,math,statistics
from pathlib import Path
from mtp_schedule import build_weights
p=argparse.ArgumentParser();p.add_argument('out',type=Path);p.add_argument('--mode',choices=('smoke','pilot'),required=True);p.add_argument('--single');a=p.parse_args()
ref=json.loads((Path(__file__).parent/'reference.json').read_text()); hist=ref['A5D3']; cfgs={'hard_double':('hard_fp32_island_v1',.8,.2),'soft_double':('soft_mixed_fp32_island_v1',.8,.2),'hard_d3':('hard_fp32_island_v1',.4,.1)}
steps,stable,mix,evals,seqs=(10,7,5,[10],8) if a.mode=='smoke' else (304,212,152,[250,304],128)
per=163840; aux=163760
arms=['hard_double','soft_double'] if a.mode=='smoke' else list(cfgs)
if a.single:
 assert a.single in arms; arms=[a.single]
results={}
for arm in arms:
 objective,initial,final=cfgs[arm]; weights,desc=build_weights(initial,final,.3,.7,steps)
 rows=[json.loads(l) for l in (a.out/arm/'metrics.jsonl').read_text().splitlines()]; st,end=rows[0],rows[-1]; ts=[r for r in rows if r['event']=='train']; vs=[r for r in rows if r['event']=='validation']; args=st['args']; s=st['schedule']
 assert st['event']=='start' and st['step']==0 and st['resume'] is None and end['event']=='complete'
 expected=dict(mtp_objective=objective,mtp_weight=initial,mtp_final_weight=final,mtp_decay_start=.3,mtp_decay_end=.7,seed=1337,micro_batch=20,grad_accum=4,seq_len=2048,local_window=256,grad_checkpointing=True,compile=False,attn='flash',loss_backend='liger',dtype='bf16',eval_sequences=seqs,lr=.0006,muon_lr=.0008,full_softmax_at_decay=True,sampled_softmax='pr360',stage1_tokens=stable*per,decay_tokens=(steps-stable)*per,mix_start_tokens=mix*per,warmup_tokens=per,eval_interval=0 if a.mode=='smoke' else 250,save_interval=0)
 for k,v in expected.items():assert args[k]==v,(arm,k,args[k],v)
 if a.mode=='pilot':
  for k,v in hist['start']['args'].items():
   if k not in ('out_dir','data_dir','mtp_weight','mtp_final_weight'):assert args[k]==v,(arm,k,args[k],v)
  assert s['data_fingerprint']==hist['start']['schedule']['data_fingerprint']
 assert st['model_config']==dict(hist['start']['model_config'],mtp_weight=initial)
 for k,v in dict(total_steps=steps,stage1_steps=stable,mix_start_steps=mix,decay_steps=steps-stable,warmup_steps=1,tokens_per_step=per,total_scheduled_tokens=per*steps,total_auxiliary_targets=aux*steps,mtp_schedule=desc,mtp_objective=objective,head_precision_policy='fp32_head_ce_no_tf32_v1').items():assert s[k]==v,(arm,k,s[k],v)
 assert end['step']==steps and end['tokens']==per*steps and end['auxiliary_targets']==aux*steps
 assert [r['step'] for r in ts]==list(range(1,steps+1));assert [r['step'] for r in vs]==evals
 for i,r in enumerate(ts,1):
  assert all(math.isfinite(r[k]) for k in ('loss','ntp_loss','mtp_loss','weighted_mtp_loss','grad_norm','tokens_per_second','mtp_weight_current')) and r['tokens_per_second']>0
  assert r['tokens']==i*per and r['auxiliary_targets']==i*aux and r['auxiliary_targets_this_step']==aux
  assert math.isclose(r['mtp_weight_current'],weights[i-1],abs_tol=1e-12,rel_tol=0)
  assert abs(r['loss']-r['ntp_loss']-r['weighted_mtp_loss'])<1e-4
  assert math.isclose(r['weighted_mtp_loss'],r['mtp_loss']*weights[i-1],abs_tol=1e-5,rel_tol=1e-6)
  assert r['mtp_objective']==objective and r['head_precision_policy']=='fp32_head_ce_no_tf32_v1'
  if a.mode=='pilot':
   for k,v in hist['geometry'][i-1].items():assert r[k]==v,(arm,i,k,r[k],v)
  e=r['extra_teacher_ce_positions_this_step']; assert 0<=e<=aux and e%(20*2047)==0
  if arm!='soft_double' or i>stable or r['candidate_min']==32768:assert e==0
  elif r['candidate_max']<32768:assert e==aux
 for r in vs:assert r['tokens']==r['step']*per and r['sequences']==seqs and r['full_vocabulary'] and math.isfinite(r['loss']) and math.isclose(r['perplexity'],math.exp(r['loss']),rel_tol=1e-9)
 for f in ('mix_start.pt','stage1_end.pt','final_l3_mix.pt'):assert (a.out/arm/f).is_file()
 results[arm]=(st,ts,vs)
 print(arm,'PASS','CE',vs[-1]['loss'],'PPL',vs[-1]['perplexity'],'ordinary',per*steps,'aux',aux*steps,'extra',sum(r['extra_teacher_ce_positions_this_step'] for r in ts),'tok/s',len(ts)/sum(1/r['tokens_per_second'] for r in ts),'peak allocated GiB',max(r['peak_allocated_bytes'] for r in ts)/2**30,'peak reserved GiB',max(r['peak_reserved_bytes'] for r in ts)/2**30)
if not a.single:
 for arm in arms[1:]:
  b=results[arm]; h=results[arms[0]]
  assert b[0]['schedule']['data_fingerprint']==h[0]['schedule']['data_fingerprint']
  for x,y in zip(b[1],h[1]):
   for k in ('step','tokens','stage','candidate_min','candidate_max','lr','muon_lr','auxiliary_targets'):assert x[k]==y[k],(arm,k)
 delta=results['hard_double'][2][-1]['loss']-results['soft_double'][2][-1]['loss']
 print('Matched Double Hard minus Soft CE:',delta,'PPL reduction:',-math.expm1(-delta)*100,'%')
 print('A6 REMOTE',a.mode.upper(),'AUDIT PASS —', 'diagnostic only' if a.mode=='smoke' else 'exploratory one-seed quality comparison')
