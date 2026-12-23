"""Pure, deterministic schedule; update numbers are one-based."""
import math


def validate_dynamic(initial, final, start, end):
    if not math.isfinite(initial) or initial < 0:
        raise ValueError("Invalid initial MTP weight")
    if final is None:
        return
    if not math.isfinite(final) or not 0 <= final < initial:
        raise ValueError("Dynamic MTP requires 0 <= final < initial")
    if not (math.isfinite(start) and math.isfinite(end) and 0 <= start < end <= 1):
        raise ValueError("Require 0 <= decay start < decay end <= 1")


def build_weights(initial, final, start, end, total_steps):
    validate_dynamic(initial, final, start, end)
    if total_steps < 1:
        raise ValueError("Positive update count required")
    if final is None:
        return (initial,) * total_steps, None
    first = math.ceil(start * total_steps)
    last = math.ceil(end * total_steps)
    if first >= last:
        raise ValueError("MTP decay boundaries coincide after rounding")
    weights = []
    for u in range(1, total_steps + 1):
        if u <= first:
            w = initial
        elif u >= last:
            w = final  # exact zero when requested, not a floating residual
        else:
            w = initial + (final - initial) * ((u - first) / (last - first))
        weights.append(w)
    return tuple(weights), dict(kind="linear", initial=initial, final=final,
                                start_fraction=start, end_fraction=end,
                                start_update=first, end_update=last)
