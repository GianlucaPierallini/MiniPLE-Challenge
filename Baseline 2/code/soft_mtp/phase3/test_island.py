import os, unittest, math
import torch
import torch.nn.functional as F
from model import MiniPLE, MiniPLEConfig
from model_a6_island import HardIslandMiniPLE, SoftIslandMiniPLE

CUDA = os.environ.get('A6_CUDA_TEST') == '1'

def ce(h,w,y):
    return F.cross_entropy(F.linear(h,w).reshape(-1,w.shape[0]),y.reshape(-1))

def reference(h,a,w,y,c,lam,soft):
    sw = w if c is None else w.index_select(0,c)
    sy = y if c is None else torch.searchsorted(c,y.contiguous())
    ntp=ce(h,sw,sy)
    if not soft: return ntp + lam*ce(a,w,y[:,1:])
    q=F.linear(h[:,1:].detach(),w.detach()).softmax(-1)
    logp=F.linear(a,w.detach()).log_softmax(-1)
    kl=(q*(q.clamp_min(1e-30).log()-logp)).sum(-1).mean()
    return ntp + lam*(ce(a.detach(),w,y[:,1:])+kl)

class IslandTests(unittest.TestCase):
    def check_model(self,device,backend,dtype,gc,attn='sdpa'):
        torch.manual_seed(1337)
        cfg=MiniPLEConfig(vocab_size=128,max_seq_len=8,n_layers=2,d_model=64,d_ff=128,n_heads=4,n_kv_heads=2,head_dim=16,local_window=4,attention_pattern='GL',ple_dim=8,attn_backend=attn,loss_backend=backend,ce_chunk_size=8,mtp_weight=.4,gradient_checkpointing=gc)
        hard=HardIslandMiniPLE(cfg).to(device); soft=SoftIslandMiniPLE(cfg).to(device)
        soft.load_state_dict(hard.state_dict())
        self.assertEqual(hard.num_parameters(),soft.num_parameters())
        x=torch.randint(0,64,(2,6),device=device);y=torch.randint(0,64,(2,6),device=device)
        c=torch.cat((torch.arange(64,device=device),torch.arange(96,112,device=device)))
        for cand in (None,c):
            kw={} if cand is None else {'sampled_candidates':cand,'sampled_targets':torch.searchsorted(cand,y.contiguous())}
            for lam in (.4,.1):
                values=[]
                for model in (hard,soft):
                    with torch.autocast(device,dtype=dtype,enabled=dtype==torch.bfloat16):
                        actual=model(x,y,return_loss_components=True,mtp_weight_override=lam,**kw)
                        h=model._decoder(x)
                        with torch.autocast(device,enabled=False):
                            h=h.float();a=model.mtp_proj(h[:,:-1]);w=model.token_embedding.weight.float()
                            ref=reference(h,a,w,y,cand,lam,model.soft)
                    named=tuple(model.named_parameters());params=tuple(p for _,p in named)
                    gs=torch.autograd.grad(actual[0],params,allow_unused=True);rs=torch.autograd.grad(ref,params,allow_unused=True)
                    ds=base=0.;focus=None
                    for (name,_),g,r in zip(named,gs,rs):
                        if r is None:self.assertIsNone(g);continue
                        self.assertIsNotNone(g);self.assertTrue(torch.isfinite(g).all().item());self.assertTrue(torch.isfinite(r).all().item())
                        e=(g.float()-r.float()).square().sum().item(); b=r.float().square().sum().item()
                        ds+=e;base+=b
                        if name=='mtp_proj.weight':self.assertGreater(b,0);focus=math.sqrt(e/b)
                    self.assertIsNotNone(focus);rel=math.sqrt(ds/max(base,1e-30));limit=.05 if dtype==torch.bfloat16 else .001 if device=='cuda' else 3e-5
                    print(f'{device}/{backend}/{dtype}/{attn} gc={gc} candidates={128 if cand is None else len(cand)} lambda={lam} soft={model.soft} relative_L2={rel:.7g} projection_relative_L2={focus:.7g}',flush=True)
                    self.assertLess(rel,limit);self.assertLess(focus,limit)
                    values.append(actual)
                for a,b in zip(*values):torch.testing.assert_close(a,b,rtol=1e-6,atol=1e-6)
            # Zero auxiliary weight: precision-matched NTP, no projection gradient.
            with torch.autocast(device,dtype=dtype,enabled=dtype==torch.bfloat16):
                h0=hard(x,y,mtp_weight_override=0,**kw);s0=soft(x,y,mtp_weight_override=0,**kw)
            torch.testing.assert_close(h0,s0,rtol=0,atol=0)
            self.assertIsNone(torch.autograd.grad(s0,soft.mtp_proj.weight,allow_unused=True)[0])
        baseline=MiniPLE(cfg).to(device);baseline.load_state_dict(hard.state_dict())
        for m in (baseline,hard,soft):m.eval()
        with torch.no_grad(),torch.autocast(device,dtype=dtype,enabled=dtype==torch.bfloat16):
            expected=baseline(x,y)
            for m in (hard,soft):torch.testing.assert_close(m(x,y),expected,rtol=0,atol=0)
        soft.train()
        with self.assertRaises(ValueError):soft(x,y,sampled_candidates=c)
        bad=y.clone();bad[0,0]=-100
        with self.assertRaises(ValueError):soft(x,bad)
    def test_cpu(self):
        for gc in (False,True):
            for dtype in (torch.float32,torch.bfloat16):self.check_model('cpu','chunked',dtype,gc)
    @unittest.skipUnless(CUDA,'Run with A6_CUDA_TEST=1 for GPU tests')
    def test_cuda(self):
        self.assertTrue(torch.cuda.is_available())
        for attn,dtype,gc in [('sdpa',torch.float32,True),('sdpa',torch.bfloat16,False),('sdpa',torch.bfloat16,True),('flash',torch.bfloat16,True)]:
            self.check_model('cuda','liger',dtype,gc,attn)

if __name__=='__main__':
    torch.set_float32_matmul_precision('highest');torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    unittest.main(verbosity=2)
