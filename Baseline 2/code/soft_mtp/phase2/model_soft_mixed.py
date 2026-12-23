"""A6 mixed v1: preserve A5-D3 CE values and direct output gradients.
Only the auxiliary hidden gradient is replaced by the full-vocab KL signal.
Packed, unmasked labels only. Full-vocab batches use the two-CE routing.
"""
import math
import torch
import torch.nn.functional as F
from model import MiniPLE
from soft_mtp import route_full


class MixedSoftMiniPLE(MiniPLE):
    def forward(self, input_ids, targets=None, return_logits=False,
                sampled_candidates=None, sampled_targets=None,
                return_loss_components=False, mtp_weight_override=None):
        weight = self.cfg.mtp_weight if mtp_weight_override is None else mtp_weight_override
        if not math.isfinite(weight) or weight < 0:
            raise ValueError('Invalid MTP weight')
        if weight > 0 and self.mtp_proj is None:
            raise ValueError('MTP requires an initialized projection')
        if return_loss_components and (targets is None or return_logits):
            raise ValueError('Loss components require targets and return_logits=False')
        if (sampled_candidates is None) != (sampled_targets is None):
            raise ValueError('Provide both sampled candidates and targets')
        if targets is None or not self.training or weight == 0:
            return super().forward(input_ids, targets, return_logits,
                                   sampled_candidates, sampled_targets,
                                   return_loss_components, mtp_weight_override)
        if input_ids.ndim != 2 or input_ids.shape != targets.shape or input_ids.size(1) < 2:
            raise ValueError('Expected matching [B,T], T>=2')
        if ((targets < 0) | (targets >= self.cfg.vocab_size)).any().item():
            raise ValueError('Masked or out-of-vocabulary targets are not supported')
        h = self._decoder(input_ids)
        a = self.mtp_proj(h[:, :-1])
        d = self.cfg.d_model
        y_aux = targets[:, 1:].reshape(-1)
        w = self.token_embedding.weight
        if sampled_candidates is None:
            # Equal support: the teacher CE also supplies the correction.
            ntp = self._linear_ce(route_full(h, a, weight).reshape(-1, d), targets.reshape(-1))
            aux = self._linear_ce(a.reshape(-1, d), y_aux)
            loss = ntp + weight * aux
        else:
            # Identical candidate gather and dtype handling to the hard control.
            if sampled_candidates.ndim != 1 or sampled_targets.numel() != targets.numel():
                raise ValueError('Invalid candidate/target shape')
            sw = w.index_select(0, sampled_candidates)
            if h.dtype in {torch.float16, torch.bfloat16}:
                sw = sw.to(h.dtype)
            ntp = self._linear_ce(h.reshape(-1, d), sampled_targets.reshape(-1), weight=sw)
            aux = self._linear_ce(a.reshape(-1, d), y_aux)
            # Both reductions have B*(T-1) rows, no T/(T-1) factor.
            # Teacher and output W are detached ONLY in this extra CE.
            routed_teacher = h[:, 1:].detach() + (a.detach() - a).to(h.dtype)
            c = self._linear_ce(routed_teacher.reshape(-1, d), y_aux, weight=w.detach())
            loss = ntp + weight * (aux + (c - c.detach()))
        if return_loss_components:
            return loss, ntp.detach(), aux.detach()
        if return_logits:
            return {'loss': loss, 'logits': F.linear(h, w)}
        return loss
