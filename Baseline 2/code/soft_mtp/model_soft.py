"""Isolated full-softmax MiniPLE prototype. Does NOT replace model.py/train.py.
Sampled training intentionally rejected until the mixed objective is validated
with the real fused CE backend. Use original MiniPLE for hard control.
"""
import math
import torch.nn.functional as F
from model import MiniPLE
from soft_mtp import route_full


class SoftMiniPLE(MiniPLE):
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
        if targets is None or not self.training or weight == 0:
            return super().forward(input_ids, targets, return_logits,
                                   sampled_candidates, sampled_targets,
                                   return_loss_components, mtp_weight_override)
        if sampled_candidates is not None or sampled_targets is not None:
            raise NotImplementedError('A6 full-softmax prototype: sampled training not enabled')
        if input_ids.shape != targets.shape or input_ids.ndim != 2 or input_ids.size(1) < 2:
            raise ValueError('Expected matching [B,T] tensors, T>=2')
        # Packed MiniPLE data contains valid IDs at all positions. Reject masks.
        if ((targets < 0) | (targets >= self.cfg.vocab_size)).any().item():
            raise ValueError('Masked or out-of-vocabulary targets are not supported')
        h = self._decoder(input_ids)
        a = self.mtp_proj(h[:, :-1])
        aux = self._linear_ce(a.reshape(-1, self.cfg.d_model), targets[:, 1:].reshape(-1))
        routed = route_full(h, a, weight)
        ntp = self._linear_ce(routed.reshape(-1,self.cfg.d_model), targets.reshape(-1))
        loss = ntp + weight * aux
        if return_loss_components:
            return loss, ntp.detach(), aux.detach()
        if return_logits:
            return {'loss': loss, 'logits': F.linear(h, self.token_embedding.weight)}
        return loss
