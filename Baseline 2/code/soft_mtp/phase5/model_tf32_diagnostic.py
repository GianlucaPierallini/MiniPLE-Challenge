"""A6 precision-island pair. Training head/CE in FP32, decoder autocast unchanged.
No new weights. Evaluation uses the original pure NTP path.
"""
import math
import torch
import torch.nn.functional as F
from model import MiniPLE

POLICY = 'diagnostic_tf32_allowed_not_training'
HARD = 'hard_fp32_island_v1'
SOFT = 'soft_mixed_fp32_island_v1'


def route_full(h, a, weight):
    correction = (a.detach() - a) * (weight * h.shape[1] / a.shape[1])
    return torch.cat((h[:, :1], h[:, 1:] + correction), dim=1)


class HardIslandMiniPLE(MiniPLE):
    soft = False

    def forward(self, input_ids, targets=None, return_logits=False,
                sampled_candidates=None, sampled_targets=None,
                return_loss_components=False, mtp_weight_override=None):
        if targets is None or not self.training:
            return super().forward(input_ids, targets, return_logits,
                                   sampled_candidates, sampled_targets,
                                   return_loss_components, mtp_weight_override)
        weight = self.cfg.mtp_weight if mtp_weight_override is None else mtp_weight_override
        if not math.isfinite(weight) or weight < 0:
            raise ValueError('Invalid MTP weight')
        if weight > 0 and self.mtp_proj is None:
            raise ValueError('MTP requires an initialized projection')
        if return_loss_components and return_logits:
            raise ValueError('Loss components require return_logits=False')
        if (sampled_candidates is None) != (sampled_targets is None):
            raise ValueError('Provide both sampled candidates and targets')
        if input_ids.ndim != 2 or input_ids.shape != targets.shape or (weight > 0 and input_ids.size(1) < 2):
            raise ValueError('Expected matching [B,T], T>=2 for active MTP')
        if ((targets < 0) | (targets >= self.cfg.vocab_size)).any().item():
            raise ValueError('Masked or out-of-vocabulary targets are not supported')
        if sampled_candidates is not None and (sampled_candidates.ndim != 1 or sampled_targets.numel() != targets.numel()):
            raise ValueError('Invalid candidate/target shape')
        h = self._decoder(input_ids)
        # Experimental diagnostic only; not a production training policy.
        if h.is_cuda and not torch.backends.cuda.matmul.allow_tf32:
            raise RuntimeError('TF32 diagnostic requires TF32 matmul enabled')
        with torch.autocast(device_type=h.device.type, enabled=False):
            h = h.float()
            w = self.token_embedding.weight.float()
            d = self.cfg.d_model
            def ce(z, y, ww=w):
                return self._linear_ce(z.reshape(-1, d), y.reshape(-1), weight=ww)
            a = self.mtp_proj(h[:, :-1]) if weight > 0 else None
            if sampled_candidates is None:
                routed = route_full(h, a, weight) if self.soft and a is not None else h
                ntp = ce(routed, targets)
            else:
                ntp = ce(h, sampled_targets, w.index_select(0, sampled_candidates))
            aux = ce(a, targets[:, 1:]) if a is not None else None
            loss = ntp if aux is None else ntp + weight * aux
            if self.soft and a is not None and sampled_candidates is not None:
                teacher = h[:, 1:].detach() + (a.detach() - a)
                correction = ce(teacher, targets[:, 1:], w.detach())
                loss = loss + weight * (correction - correction.detach())
            if return_loss_components:
                return loss, ntp.detach(), None if aux is None else aux.detach()
            if return_logits:
                return {'loss': loss, 'logits': F.linear(h, w)}
            return loss


class SoftIslandMiniPLE(HardIslandMiniPLE):
    soft = True
