import unittest
import torch
import torch.nn.functional as F
from soft_mtp import route_full, dense_ce, mixed_dense_proof
from model import MiniPLE, MiniPLEConfig
from model_soft import SoftMiniPLE


def tensors(B=2,T=5,D=4,V=11):
    torch.manual_seed(1337)
    h=torch.randn(B,T,D,dtype=torch.float64,requires_grad=True)
    a=torch.randn(B,T-1,D,dtype=torch.float64,requires_grad=True)
    w=torch.randn(V,D,dtype=torch.float64,requires_grad=True)
    y=torch.randint(0,V,(B,T))
    return h,a,w,y


def explicit_kl(h,a,w):
    q=F.linear(h[:,1:].detach(),w.detach()).softmax(-1)
    p=F.linear(a,w.detach()).log_softmax(-1)
    return (q*(q.log()-p)).sum(-1).mean()


class GradientTests(unittest.TestCase):
    def test_exact_full_gradient(self):
        for T in (2,3,7):
            for lam in (0.,.1,.4,1.):
                h,a,w,y=tensors(T=T)
                hard=dense_ce(h,w,y)+lam*dense_ce(a,w,y[:,1:])
                routed=route_full(h,a,lam)
                torch.testing.assert_close(routed,h,rtol=0,atol=0)
                soft=dense_ce(routed,w,y)+lam*dense_ce(a,w,y[:,1:])
                # Surrogate has ordinary NTP gradient, hard auxiliary direct W
                # gradient, and explicit detached-teacher KL student gradient.
                ref=dense_ce(h,w,y)+lam*(dense_ce(a.detach(),w,y[:,1:])+explicit_kl(h,a,w))
                torch.testing.assert_close(soft,hard,rtol=0,atol=0)
                for g,r in zip(torch.autograd.grad(soft,(h,a,w)),torch.autograd.grad(ref,(h,a,w))):
                    torch.testing.assert_close(g,r,rtol=1e-12,atol=1e-12)
    def test_exact_mixed_gradient(self):
        h,a,w,y=tensors()
        # proper subset guaranteed by construction
        y=y%5; c=torch.tensor([0,1,2,3,4,7,9]); lam=.4
        ntp=dense_ce(h,w[c],torch.searchsorted(c,y.contiguous()))
        hard=ntp+lam*dense_ce(a,w,y[:,1:])
        soft=mixed_dense_proof(h,a,w,y,c,lam)
        ref=ntp+lam*(dense_ce(a.detach(),w,y[:,1:])+explicit_kl(h,a,w))
        torch.testing.assert_close(soft,hard,rtol=0,atol=0)
        for g,r in zip(torch.autograd.grad(soft,(h,a,w)),torch.autograd.grad(ref,(h,a,w))):
            torch.testing.assert_close(g,r,rtol=1e-12,atol=1e-12)
    def test_naive_mixed_is_not_full_kl(self):
        h,a,w,y=tensors(); y=y%5; c=torch.tensor([0,1,2,3,4,7,9]); lam=.4
        naive=dense_ce(route_full(h,a,lam),w[c],torch.searchsorted(c,y.contiguous()))+lam*dense_ce(a,w,y[:,1:])
        g,=torch.autograd.grad(naive,a)
        r,=torch.autograd.grad(lam*explicit_kl(h,a,w),a)
        self.assertGreater((g-r).abs().max().item(),1e-5)


class ModelTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(1337)
        cfg=MiniPLEConfig(vocab_size=32,max_seq_len=8,n_layers=2,d_model=32,d_ff=64,n_heads=4,n_kv_heads=2,head_dim=8,local_window=4,attention_pattern='GL',ple_dim=8,attn_backend='sdpa',loss_backend='chunked',ce_chunk_size=8,mtp_weight=.4)
        self.hard=MiniPLE(cfg); self.soft=SoftMiniPLE(cfg)
        self.soft.load_state_dict(self.hard.state_dict())
        z=torch.randint(0,32,(2,7)); self.x=z[:,:-1].contiguous(); self.y=z[:,1:].contiguous()
    def test_forward_and_gradients(self):
        self.assertEqual(self.hard.num_parameters(),self.soft.num_parameters())
        for lam in (.4,.1):
            hard=self.hard(self.x,self.y,mtp_weight_override=lam,return_loss_components=True)
            soft=self.soft(self.x,self.y,mtp_weight_override=lam,return_loss_components=True)
            for a,b in zip(hard,soft):torch.testing.assert_close(a,b,rtol=0,atol=0)
            h=self.soft._decoder(self.x); a=self.soft.mtp_proj(h[:,:-1]); w=self.soft.token_embedding.weight
            ref=dense_ce(h,w,self.y)+lam*(dense_ce(a.detach(),w,self.y[:,1:])+explicit_kl(h,a,w))
            params=tuple(self.soft.parameters())
            for g,r in zip(torch.autograd.grad(soft[0],params,allow_unused=True),torch.autograd.grad(ref,params,allow_unused=True)):
                if r is None:self.assertIsNone(g)
                else:torch.testing.assert_close(g,r,rtol=2e-5,atol=2e-6)
    def test_eval_and_zero(self):
        self.hard.eval();self.soft.eval()
        for lam in (.4,.1,0.):
            a=self.hard(self.x,self.y,mtp_weight_override=lam,return_loss_components=True)
            b=self.soft(self.x,self.y,mtp_weight_override=lam,return_loss_components=True)
            torch.testing.assert_close(a[0],b[0],rtol=0,atol=0);self.assertIsNone(b[2])
        self.soft.train();loss,ntp,aux=self.soft(self.x,self.y,mtp_weight_override=0,return_loss_components=True)
        self.assertIsNone(aux);loss.backward();self.assertIsNone(self.soft.mtp_proj.weight.grad)
    def test_causality_and_guards(self):
        x=self.x.clone(); x[:,3:]=(x[:,3:]+1)%32
        a=self.soft(self.x,return_logits=True)['logits'];b=self.soft(x,return_logits=True)['logits']
        torch.testing.assert_close(a[:,:3],b[:,:3],rtol=0,atol=0)
        with self.assertRaises(NotImplementedError):self.soft(self.x,self.y,sampled_candidates=torch.arange(32),sampled_targets=self.y)
        y=self.y.clone(); y[0,0]=-100
        with self.assertRaises(ValueError):self.soft(self.x,y)
        with self.assertRaises(ValueError):self.soft(self.x[:,:1],self.y[:,:1])

if __name__=='__main__':unittest.main(verbosity=2)
