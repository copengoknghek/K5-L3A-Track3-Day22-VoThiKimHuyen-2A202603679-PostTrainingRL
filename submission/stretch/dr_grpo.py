"""Bonus S4: Dr. GRPO objective variant and sequence-level importance ratio (GSPO).

Dr. GRPO (Liu et al., 2025) removes two structural biases from vanilla GRPO:
1. Difficulty bias: removes division by group reward std -> A_i = r_i - mean_g.
2. Length bias: replaces per-sequence 1/|o_i| averaging with a constant denominator
   B * max_len so every token contributes equally regardless of completion length.
"""

import math

from rlvr.objectives import clipped_token_loss, group_advantages


def dr_grpo_advantages(rewards: list[float], G: int) -> tuple[list[float], float]:
    """Unbiased Dr. GRPO advantages: subtract group mean without dividing by group std."""
    return group_advantages(rewards, G, scale="none", eps=0.0)


def dr_grpo_aggregate_loss(
    per_token: list[list[float]], mask: list[list[int]], max_len: int
) -> float:
    """Aggregate kept token losses using constant denominator B * max_len."""
    if isinstance(max_len, bool) or not isinstance(max_len, int) or max_len < 1:
        raise ValueError("max_len phải là int dương.")
    if not isinstance(per_token, list) or not isinstance(mask, list) or len(per_token) != len(mask):
        raise ValueError("per_token và mask phải là hai list cùng độ dài.")
    if not per_token:
        return 0.0

    total = 0.0
    for t_row, m_row in zip(per_token, mask):
        if not isinstance(t_row, list) or not isinstance(m_row, list) or len(t_row) != len(m_row):
            raise ValueError("Mỗi hàng của per_token và mask phải cùng độ dài.")
        for t, m in zip(t_row, m_row):
            if isinstance(t, bool) or not isinstance(t, (int, float)) or not math.isfinite(t):
                raise ValueError("Token loss phải là số hữu hạn.")
            if isinstance(m, bool) or not isinstance(m, int) or m not in (0, 1):
                raise ValueError("Mask phải là int 0 hoặc 1.")
            if m == 1:
                total += float(t)

    return float(total / (len(per_token) * max_len))


def dr_grpo_batch_loss(
    rewards: list[float],
    token_ratios: list[list[float]],
    mask: list[list[int]],
    G: int,
    max_len: int,
    eps_low: float = 0.2,
    eps_high: float | None = None,
) -> float:
    """End-to-end Dr. GRPO batch objective combining unbiased advantage, clip, and constant norm."""
    if len(rewards) != len(token_ratios) or len(rewards) != len(mask):
        raise ValueError("rewards, token_ratios và mask phải có cùng số completion.")
    advantages, _ = dr_grpo_advantages(rewards, G)
    per_token = [
        [clipped_token_loss(r, adv, eps_low=eps_low, eps_high=eps_high) for r in row]
        for row, adv in zip(token_ratios, advantages)
    ]
    return dr_grpo_aggregate_loss(per_token, mask, max_len)


def sequence_importance_ratio(token_ratios: list[float], mask: list[int]) -> float:
    """Sequence-level geometric-mean importance ratio (GSPO): exp(mean(log(rho_t)))."""
    if not isinstance(token_ratios, list) or not isinstance(mask, list) or len(token_ratios) != len(mask):
        raise ValueError("token_ratios và mask phải là hai list cùng độ dài.")
    kept_logs: list[float] = []
    for r, m in zip(token_ratios, mask):
        if isinstance(m, bool) or not isinstance(m, int) or m not in (0, 1):
            raise ValueError("Mask phải là 0 hoặc 1.")
        if isinstance(r, bool) or not isinstance(r, (int, float)) or not math.isfinite(r) or r <= 0.0:
            raise ValueError("ratio phải là số thực dương hữu hạn.")
        if m == 1:
            kept_logs.append(math.log(float(r)))
    if not kept_logs:
        return 1.0
    return float(math.exp(sum(kept_logs) / len(kept_logs)))
