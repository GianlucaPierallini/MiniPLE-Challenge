"""Audit completed A5-D logs, including zero-weight accounting and resume."""
import argparse
import json
import math
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from mtp_schedule import build_weights


def require(condition, message):
    if not condition: raise ValueError(message)


def check(path):
    require((path/'status').read_text().strip()=='complete', 'Run is not complete')
    rows=[json.loads(line) for line in (path/'metrics.jsonl').read_text().splitlines() if line.strip()]
    require(rows[0]['event']=='start' and rows[-1]['event']=='complete','Missing start/complete')
    start,complete=rows[0],rows[-1];s=start['schedule'];a=start['args'];total=s['total_steps'];offset=start['step']
    w,spec=build_weights(a['mtp_weight'],a['mtp_final_weight'],a['mtp_decay_start'],a['mtp_decay_end'],total)
    require(s['mtp_schedule']==spec,'Schedule metadata mismatch')
    require(a['log_interval']==1,'Audit requires per-step logs')
    per_step=a['micro_batch']*a['grad_accum']*(a['seq_len']-1)
    prefix=[0]
    for weight in w:prefix.append(prefix[-1]+(per_step if weight>0 else 0))
    require(s['total_auxiliary_targets']==prefix[-1] and complete['auxiliary_targets']==prefix[-1],'Auxiliary target total mismatch')
    require(s['active_auxiliary_updates']==sum(v>0 for v in w),'Active step mismatch')
    train=[r for r in rows if r['event']=='train'];val=[r for r in rows if r['event']=='validation']
    require([r['step'] for r in train]==list(range(offset+1,total+1)),'Missing or duplicate train step')
    max_error=0.
    for r in train:
        u=r['step'];weight=w[u-1]
        for k in ('loss','ntp_loss','mtp_loss','weighted_mtp_loss','grad_norm','mtp_weight_current'):
            require(math.isfinite(r[k]),f'Step {u}: nonfinite {k}')
        require(r['mtp_weight_current']==weight,f'Step {u}: MTP weight mismatch')
        require(r['tokens']==u*s['tokens_per_step'],f'Step {u}: ordinary target count mismatch')
        require(r['auxiliary_targets']==prefix[u] and r['auxiliary_targets_this_step']==prefix[u]-prefix[u-1],f'Step {u}: auxiliary count mismatch')
        require(r['loss_kind']==('ntp_plus_mtp' if weight>0 else 'ntp'),f'Step {u}: objective kind mismatch')
        require(math.isclose(r['weighted_mtp_loss'],weight*r['mtp_loss'],rel_tol=1e-6,abs_tol=1e-7),f'Step {u}: weighted term mismatch')
        if weight==0:require(r['mtp_loss']==0 and r['loss']==r['ntp_loss'],f'Step {u}: nonzero auxiliary loss')
        error=abs(r['loss']-r['ntp_loss']-r['weighted_mtp_loss']);max_error=max(max_error,error)
        require(error<=1e-5,f'Step {u}: composite loss mismatch ({error})')
    expected=[u for u in range(offset+1,total+1) if u==total or (a['eval_interval']>0 and u%a['eval_interval']==0)]
    require([r['step'] for r in val]==expected,'Validation steps mismatch')
    require(all(r['full_vocabulary'] and r['sequences']==a['eval_sequences'] and math.isfinite(r['loss']) for r in val),'Validation mismatch')
    require(complete['step']==total and complete['tokens']==total*s['tokens_per_step'],'Completion count mismatch')
    print(f'PASS {path}: updates={len(train)}, active MTP={s["active_auxiliary_updates"]}/{total}, auxiliary targets={prefix[-1]}, final CE={val[-1]["loss"]:.9f}, max composition error={max_error:.3g}')
    return start,{r['step']:r for r in train},val[-1]


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('paths',nargs='+',type=Path);p.add_argument('--reference',type=Path);a=p.parse_args()
    reference=check(a.reference) if a.reference else None
    for path in a.paths:
        start,rows,val=check(path)
        if reference:
            rs,rr,rv=reference
            require(start['schedule']==rs['schedule'],'Reference schedule differs')
            require(start['model_config']==rs['model_config'],'Reference model config differs')
            fields=('loss','ntp_loss','mtp_loss','grad_norm')
            require(rows.keys()<=rr.keys(),'Reference does not cover resumed updates')
            print('Max absolute deltas vs reference (reported, not silently accepted):')
            for k in fields:print(f'  {k}: {max(abs(r[k]-rr[u][k]) for u,r in rows.items()):.9g}')
            print(f'  final validation: {abs(val["loss"]-rv["loss"]):.9g}')
if __name__=='__main__':main()
