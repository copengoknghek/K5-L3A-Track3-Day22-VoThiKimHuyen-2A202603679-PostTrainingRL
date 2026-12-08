"""Worked hand-calculated tests for Bonus S4 (Dr. GRPO and GSPO sequence ratio)."""

import pytest

from rlvr.objectives import aggregate_loss, group_advantages
from submission.stretch.dr_grpo import (
    dr_grpo_advantages,
    dr_grpo_aggregate_loss,
    dr_grpo_batch_loss,
    sequence_importance_ratio,
)


def test_hand_example_removes_difficulty_bias():
    """So sánh tính tay GRPO vs Dr. GRPO trên 2 nhóm có độ khó khác nhau (G = 4).

    Nhóm 1: [1, 0, 0, 1] -> mean = 0.5, sample std = sqrt(1/3) = 0.577350...
      - GRPO adv = [0.5/(sqrt(1/3)+1e-4), ...] ≈ [+0.8659, -0.8659, -0.8659, +0.8659]
      - Dr. GRPO adv = [+0.5, -0.5, -0.5, +0.5]
    Nhóm 2: [1, 0, 0, 0] -> mean = 0.25, sample std = 0.5
      - GRPO adv = [0.75/(0.5+1e-4), ...] ≈ [+1.4997, -0.4999, -0.4999, -0.4999]
      - Dr. GRPO adv = [+0.75, -0.25, -0.25, -0.25]
    """
    rewards = [1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0]
    grpo_adv, z_grpo = group_advantages(rewards, G=4, scale="group", eps=1e-4)
    dr_adv, z_dr = dr_grpo_advantages(rewards, G=4)

    assert z_grpo == 0.0 and z_dr == 0.0
    assert dr_adv == pytest.approx([0.5, -0.5, -0.5, 0.5, 0.75, -0.25, -0.25, -0.25])
    # Vanilla GRPO inflates Group 2's positive advantage by 1.732x vs Group 1 due to smaller std,
    # while Dr. GRPO keeps exact (1 - p) ratio = 0.75 / 0.50 = 1.5x.
    assert grpo_adv[4] / grpo_adv[0] == pytest.approx(1.7318, rel=1e-3)
    assert dr_adv[4] / dr_adv[0] == pytest.approx(1.5)


def test_hand_example_removes_length_bias():
    """Tính tay so sánh 3 cách gộp loss trên [[-1.0], [1.0, 1.0, 1.0]], max_len = 4:
    - GRPO:     mean([-1.0, mean([1, 1, 1])]) = (-1 + 1) / 2 = 0.0
    - DAPO:     (-1 + 1 + 1 + 1) / (1 + 3)    = 2 / 4        = 0.5
    - Dr. GRPO: (-1 + 1 + 1 + 1) / (2 * 4)    = 2 / 8        = 0.25
    """
    per_token = [[-1.0], [1.0, 1.0, 1.0]]
    mask = [[1], [1, 1, 1]]

    assert aggregate_loss(per_token, mask, "grpo") == pytest.approx(0.0)
    assert aggregate_loss(per_token, mask, "dapo") == pytest.approx(0.5)
    assert dr_grpo_aggregate_loss(per_token, mask, max_len=4) == pytest.approx(0.25)


def test_hand_example_end_to_end_dr_grpo_batch_loss():
    """Ví dụ tính tay đầy đủ Dr. GRPO với G = 2, max_len = 4, eps = 0.2:
    - rewards = [1.0, 0.0] -> dr_grpo advantages = [+0.5, -0.5]
    - completion 0 (adv = +0.5, 2 token): ratios = [1.25, 1.0], mask = [1, 1]
        token 0: clipped=1.2 -> -min(1.25*0.5, 1.2*0.5) = -0.60
        token 1: clipped=1.0 -> -min(1.0*0.5,  1.0*0.5) = -0.50
    - completion 1 (adv = -0.5, 3 token, 1 token bị mask): ratios = [0.75, 1.0, 2.0], mask = [1, 1, 0]
        token 0: clipped=0.8 -> -min(0.75*-0.5, 0.8*-0.5) = -min(-0.375, -0.40) = +0.40
        token 1: clipped=1.0 -> -min(1.0*-0.5,  1.0*-0.5) = +0.50
        token 2: masked out
    - Tổng loss giữ lại = -0.60 - 0.50 + 0.40 + 0.50 = -0.20
    - Mẫu số hằng B * max_len = 2 * 4 = 8
    - Dr. GRPO loss = -0.20 / 8 = -0.025
    """
    loss = dr_grpo_batch_loss(
        rewards=[1.0, 0.0],
        token_ratios=[[1.25, 1.0], [0.75, 1.0, 2.0]],
        mask=[[1, 1], [1, 1, 0]],
        G=2,
        max_len=4,
        eps_low=0.2,
    )
    assert loss == pytest.approx(-0.025)


def test_hand_example_sequence_importance_ratio():
    """Trung bình nhân (GSPO) của [1.0, 4.0, 9.0] với mask [1, 1, 0] là sqrt(1*4) = 2.0."""
    assert sequence_importance_ratio([1.0, 4.0, 9.0], [1, 1, 0]) == pytest.approx(2.0)
    assert sequence_importance_ratio([2.0, 3.0], [0, 0]) == pytest.approx(1.0)
