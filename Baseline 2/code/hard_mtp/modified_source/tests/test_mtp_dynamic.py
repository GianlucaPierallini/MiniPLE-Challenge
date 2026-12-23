"""CPU tests for the dynamic MTP objective and exact update boundaries."""
from pathlib import Path
import importlib.util
import math
import sys
import unittest
from unittest.mock import patch
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mtp_schedule import build_weights, validate_dynamic
from test_mtp import model, batch
from muon import MuonAdamW

class DynamicMTPTests(unittest.TestCase):
    def test_schedule_boundaries_and_counts(self):
        for initial, final in ((.2,.1),(.2,0),(.4,.1)):
            w, spec = build_weights(initial, final, .3,.7,610)
            self.assertEqual(len(w),610)
            self.assertEqual((spec['start_update'],spec['end_update']),(183,427))
            self.assertEqual(w[:183], (initial,)*183)
            self.assertAlmostEqual(w[304],(initial+final)/2)
            self.assertEqual(w[426:], (final,)*184)
            self.assertTrue(all(a>=b for a,b in zip(w,w[1:])))
            self.assertEqual(sum(v>0 for v in w),426 if final==0 else 610)
        w,spec=build_weights(.2,0,.3,.7,5)
        self.assertEqual((spec['start_update'],spec['end_update']),(2,4))
        self.assertEqual(w,(.2,.2,.1,0,0))
        self.assertEqual(sum(v>0 for v in w)*16376,49128)
        self.assertEqual(sum(v>0 for v in build_weights(.2,0,.3,.7,610)[0])*16376,6976176)
        self.assertEqual(build_weights(.2,None,.3,.7,610),((.2,)*610,None))

    def test_invalid_schedules(self):
        for args in ((0,0,.3,.7),(.2,.3,.3,.7),(.2,-.1,.3,.7),(.2,float('nan'),.3,.7),(.2,0,.7,.3),(.2,0,-.1,.7),(.2,0,.3,1.1)):
            with self.assertRaises(ValueError): validate_dynamic(*args)
        with self.assertRaises(ValueError): build_weights(.2,0,.3,.7,1)

    def test_constant_path_exact(self):
        path = ROOT/'track_a_tools/a5d_backup/model.py'
        spec = importlib.util.spec_from_file_location('a5d_previous_model', path)
        prev = importlib.util.module_from_spec(spec); sys.modules[spec.name] = prev
        spec.loader.exec_module(prev)
        from dataclasses import asdict
        x,y=batch()
        for weight in (0,.2):
            m=model(weight)
            old=prev.MiniPLE(prev.MiniPLEConfig(**asdict(m.cfg)))
            old.load_state_dict(m.state_dict())
            candidates=torch.unique(torch.cat((y.flatten(),torch.tensor([0,31]))))
            for kwargs in ({},dict(sampled_candidates=candidates,sampled_targets=torch.searchsorted(candidates,y.contiguous()))):
                m.zero_grad(set_to_none=True);old.zero_grad(set_to_none=True)
                a=old(x,y,**kwargs);b=m(x,y,**kwargs)
                torch.testing.assert_close(a,b,rtol=0,atol=0)
                a.backward(); b.backward()
                for pa,pb in zip(old.parameters(),m.parameters()):
                    if pa.grad is None:self.assertIsNone(pb.grad)
                    else:torch.testing.assert_close(pa.grad,pb.grad,rtol=0,atol=0)

    def test_dynamic_objective_gradients(self):
        x,y=batch(); m=model(.2)
        candidates=torch.unique(torch.cat((y.flatten(),torch.tensor([0,31]))))
        for kwargs in ({},dict(sampled_candidates=candidates,sampled_targets=torch.searchsorted(candidates,y.contiguous()))):
            for weight in (.2,.15,.1):
                h=m._decoder(x)
                ntp=m(x,y,mtp_weight_override=0,**kwargs)
                aux=m._mtp_loss(h,y)
                ref=ntp+weight*aux
                loss, n, a=m(x,y,return_loss_components=True,mtp_weight_override=weight,**kwargs)
                torch.testing.assert_close(loss,ref,rtol=1e-6,atol=1e-6)
                torch.testing.assert_close(n,ntp.detach(),rtol=1e-6,atol=1e-6)
                torch.testing.assert_close(a,aux.detach(),rtol=1e-6,atol=1e-6)
                for g,r in zip(torch.autograd.grad(loss,tuple(m.parameters()),allow_unused=True),torch.autograd.grad(ref,tuple(m.parameters()),allow_unused=True)):
                    if r is None:self.assertIsNone(g)
                    else:torch.testing.assert_close(g,r,rtol=2e-5,atol=2e-6)
        self.assertEqual(m.cfg.mtp_weight,.2)

    def test_zero_skips_compute_and_muon_update(self):
        m=model(.2); x,y=batch()
        opt=MuonAdamW(m,lr=6e-4,muon_lr=8e-4,weight_decay=.1,betas=(.9,.95),compile_ns=False)
        m(x,y).backward();opt.step();opt.zero_grad(set_to_none=True)
        p=m.mtp_proj.weight; before=p.detach().clone(); momentum=opt.state[p]['momentum_buffer'].clone()
        with patch.object(m,'_mtp_loss',side_effect=AssertionError('MTP computed at zero')):
            loss,ntp,aux=m(x,y,return_loss_components=True,mtp_weight_override=0)
            self.assertIsNone(aux);torch.testing.assert_close(loss,ntp,rtol=0,atol=0)
            loss.backward();self.assertIsNone(p.grad);opt.step()
        torch.testing.assert_close(before,p,rtol=0,atol=0)
        torch.testing.assert_close(momentum,opt.state[p]['momentum_buffer'],rtol=0,atol=0)

    def test_eval_and_invalid_overrides(self):
        m=model(.2);x,y=batch();m.eval()
        with patch.object(m,'_mtp_loss',side_effect=AssertionError('MTP evaluated')):
            for w in (0,.1,.2):
                loss,ntp,aux=m(x,y,return_loss_components=True,mtp_weight_override=w)
                self.assertIsNone(aux);torch.testing.assert_close(loss,ntp,rtol=0,atol=0)
        for w in (-.1,float('inf'),float('nan')):
            with self.assertRaises(ValueError):m(x,y,mtp_weight_override=w)
        with self.assertRaises(ValueError):model(0)(x,y,mtp_weight_override=.1)

if __name__=='__main__':unittest.main()
