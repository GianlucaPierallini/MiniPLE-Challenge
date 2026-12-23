"""A6 experimental loss core. One two-ahead head, no masked labels in adapter.
The zero-valued correction changes gradients, not the numerical objective.
"""
import math
import torch
import torch.nn.functional as F


def route_full(ntp_hidden, mtp_hidden, weight):
    """Align student at t with NTP teacher at t+1; both full CE means."""
    if ntp_hidden.ndim != 3 or ntp_hidden.shape[1] < 2 or mtp_hidden.shape != ntp_hidden[:, 1:].shape:
        raise ValueError('Expected [B,T,D] and [B,T-1,D], T>=2')
    if not math.isfinite(weight) or weight < 0:
        raise ValueError('Invalid MTP weight')
    scale = weight * ntp_hidden.shape[1] / mtp_hidden.shape[1]
    # Cast correction to teacher hidden dtype; the casts retain autograd.
    correction = (mtp_hidden.detach() - mtp_hidden).to(ntp_hidden.dtype) * scale
    return torch.cat((ntp_hidden[:, :1], ntp_hidden[:, 1:] + correction), dim=1)


def dense_ce(h, w, y):
    return F.cross_entropy(F.linear(h, w).reshape(-1,w.shape[0]), y.reshape(-1))


def mixed_dense_proof(h, a, w, y, candidates, weight):
    """EXPERIMENTAL mathematical reference only, not a production loss.
    Preserve sampled NTP and full MTP CE, add a zero-valued full-teacher
    correction with detached output W and detached teacher h. The student
    receives exact full-vocabulary KL gradient; direct output W gradients
    remain those of hard MTP. Extra full CE costs compute.
    """
    if candidates.ndim != 1 or candidates.numel() == 0:
        raise ValueError('Expected nonempty 1D candidate IDs')
    sampled_y = torch.searchsorted(candidates, y.contiguous())
    if (sampled_y >= candidates.numel()).any() or not torch.equal(candidates[sampled_y], y):
        raise ValueError('All labels must belong to sorted candidates')
    ntp = dense_ce(h, w.index_select(0, candidates), sampled_y)
    aux = dense_ce(a, w, y[:, 1:])
    routed_teacher = h[:, 1:].detach() + (a.detach() - a)
    correction = dense_ce(routed_teacher, w.detach(), y[:, 1:])
    return ntp + weight * (aux + (correction - correction.detach()))
