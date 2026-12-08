"""S4: scalar Dr. GRPO loss normalization, independent of training/protocol."""

import math


def dr_grpo_loss(per_token: list[list[float]], mask: list[list[int]],
                 max_completion_length: int) -> float:
    """Sum masked token losses / (batch size * fixed maximum length).

    Inputs are already NEGATIVE clipped surrogate token losses (optional
    KL may already be included). This function only changes normalization;
    it neither calculates nor standardizes advantages. For the additional
    no-std part of Dr. GRPO use group_advantages(..., scale='none').
    Every row, including an empty or fully masked row, counts in batch size.
    Rows may be ragged but cannot exceed max_completion_length. Empty batch
    returns zero. Invalid shape, mask, numeric values or length raises ValueError.
    """
    if (type(max_completion_length) is not int or max_completion_length <= 0
            or not isinstance(per_token, list) or not isinstance(mask, list)
            or len(per_token) != len(mask)):
        raise ValueError("Invalid batch or maximum completion length")
    total = 0.0
    for losses, flags in zip(per_token, mask):
        if (not isinstance(losses, list) or not isinstance(flags, list)
                or len(losses) != len(flags) or len(losses) > max_completion_length
                or any(type(v) not in (int, float) or not math.isfinite(v) for v in losses)
                or any(type(m) is not int or m not in (0, 1) for m in flags)):
            raise ValueError("Invalid token losses, mask or row length")
        total += sum(v for v, m in zip(losses, flags) if m)
    return float(total / (len(per_token) * max_completion_length)) if per_token else 0.0
