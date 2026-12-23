"""Audit A4 experiment identity and reuse the per-update A5-D verifier."""
import argparse
from pathlib import Path
from check_a5d_run import check, require

ARMS={'A0':(256,0.,None),'A5D3':(256,.4,.1),'A4W384':(384,0.,None),
      'A4W512':(512,0.,None),'A4A5D3W384':(384,.4,.1),'A4A5D3W512':(512,.4,.1)}
MODES={'smoke':(5,1,2,0,2),'pilot':(610,2,305,100,128),'pilot50':(3050,10,1525,500,128)}

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('path',type=Path)
    p.add_argument('--arm',required=True,choices=ARMS);p.add_argument('--mode',required=True,choices=MODES)
    p.add_argument('--seed',type=int,default=1337);a=p.parse_args()
    start,rows,val=check(a.path);args=start['args'];c=start['model_config'];s=start['schedule']
    window,weight,final=ARMS[a.arm];steps,warmup,mix,interval,nval=MODES[a.mode]
    require(args['local_window']==c['local_window']==window,'Wrong local window')
    require(args['mtp_weight']==c['mtp_weight']==weight and args['mtp_final_weight']==final,'Wrong MTP treatment')
    require(args['mtp_decay_start']==.3 and args['mtp_decay_end']==.7,'Wrong MTP decay boundaries')
    require(args['seed']==a.seed and start['step']==0,'Wrong seed or nonfresh run')
    require(c['attention_pattern']=='GGLLLGLLLGLLLGLLLG' and c['global_nope'] is True,'Attention layout changed')
    require(c['vocab_size']==32768 and c['max_seq_len']==2048,'Wrong vocabulary/context')
    require(s['total_steps']==steps and s['warmup_steps']==warmup and s['mix_start_steps']==mix,'Wrong schedule')
    require(s['tokens_per_step']==16384 and args['micro_batch']==1 and args['grad_accum']==8,'Wrong batch geometry')
    require(args['eval_interval']==interval and args['eval_sequences']==nval,'Wrong validation grid')
    require(args['lr']==6e-4 and args['muon_lr']==8e-4 and args['cooldown_shape']=='linear','Wrong LR')
    require(args['attn']=='flash' and args['loss_backend']=='liger' and args['dtype']=='bf16','Wrong numerical backend')
    require(args['sampled_softmax']=='pr360' and args['full_softmax_at_decay'] and not args['compile'],'Wrong softmax/compile setting')
    require(not args['grad_checkpointing'],'Gradient checkpointing differs from matched control')
    print(f'PASS A4 identity: {a.arm}, local_window={window}, seed={a.seed}, {steps} fresh updates')
if __name__=='__main__':main()
