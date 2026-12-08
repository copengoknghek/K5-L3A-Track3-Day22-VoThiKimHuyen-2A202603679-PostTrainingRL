"""Scalar exercises for grouped policy objectives."""

import math


def _sample_std(values: list[float]) -> float:
    n = len(values)
    if n <= 1:
        return 0.0
    mean = sum(values) / n
    var = sum((x - mean) ** 2 for x in values) / (n - 1)
    return math.sqrt(var)


def group_advantages(rewards: list[float], G: int, scale: str = "group",
                     eps: float = 1e-4) -> tuple[list[float], float]:
    """Trả (advantage theo thứ tự, tỷ lệ nhóm zero-std), xem slide 54–57.

    rewards là list số hữu hạn, G là int dương, độ dài là bội của G,
    eps hữu hạn và không âm. Không nhận bool cho tham số số. Ngoài miền
    hoặc scale khác group, batch, none gây ValueError. List rỗng trả
    ([], 0.0). Chia nhóm liên tiếp, luôn trừ trung bình từng nhóm.
    scale=group chia cho std mẫu của nhóm + eps, scale=batch chia cho std
    mẫu của toàn batch + eps, scale=none chỉ trừ trung bình. Std mẫu (sample
    std) chia cho N - 1; nhóm một phần tử có std = 0. Nếu mẫu số bằng 0 thì
    advantage là 0. Đếm nhóm zero-std khi std <= 1e-8 (khớp log của TRL):
    scale=group và none dùng std của nhóm, scale=batch dùng std batch cho
    mọi nhóm. Ngưỡng 1e-8 chỉ dùng để đếm, không thay mẫu số std + eps.
    Ví dụ [1, 0, 0, 1] với G=4 cho ±0.865875430 và tỷ lệ zero-std 0.0.
    """
    # Pseudo-code
    # 1. Kiểm tra miền tham số -> ValueError. rewards rỗng -> ([], 0.0).
    # 2. Nếu scale="batch": batch_std = std mẫu (n - 1) của toàn bộ rewards.
    # 3. Với mỗi nhóm G phần tử liên tiếp:
    #        mean_g, std_g = trung bình và std mẫu của nhóm
    #        nếu std (theo scale) <= 1e-8: đếm là nhóm zero-std
    #        mẫu số: group -> std_g + eps, batch -> batch_std + eps, none -> 1
    #        advantage_i = (r_i - mean_g) / mẫu số   (mẫu số = 0 -> 0)
    # 4. return (advantages, số nhóm zero-std / số nhóm)
    if not isinstance(rewards, list):
        raise ValueError("rewards phải là list.")
    if isinstance(G, bool) or not isinstance(G, int) or G < 1:
        raise ValueError("G phải là int dương.")
    if scale not in {"group", "batch", "none"}:
        raise ValueError("scale phải là 'group', 'batch' hoặc 'none'.")
    if isinstance(eps, bool) or not isinstance(eps, (int, float)) or not math.isfinite(eps) or eps < 0.0:
        raise ValueError("eps phải là số hữu hạn không âm.")

    r_floats: list[float] = []
    for r in rewards:
        if isinstance(r, bool) or not isinstance(r, (int, float)) or not math.isfinite(r):
            raise ValueError("Mỗi phần tử trong rewards phải là số hữu hạn.")
        r_floats.append(float(r))

    if len(r_floats) % G != 0:
        raise ValueError("Độ dài rewards phải là bội của G.")
    if not r_floats:
        return ([], 0.0)

    eps_float = float(eps)
    batch_std = _sample_std(r_floats) if scale == "batch" else 0.0

    advantages: list[float] = []
    zero_std_groups = 0
    num_groups = len(r_floats) // G

    for start in range(0, len(r_floats), G):
        group = r_floats[start : start + G]
        mean_g = sum(group) / G
        std_g = _sample_std(group)

        check_std = batch_std if scale == "batch" else std_g
        if check_std <= 1e-8:
            zero_std_groups += 1

        if scale == "group":
            denom = std_g + eps_float
        elif scale == "batch":
            denom = batch_std + eps_float
        else:
            denom = 1.0

        for r in group:
            advantages.append(0.0 if denom == 0.0 else float((r - mean_g) / denom))

    return (advantages, float(zero_std_groups / num_groups))


def clipped_token_loss(ratio: float, adv: float, eps_low: float = 0.2,
                       eps_high: float | None = None) -> float:
    """Trả surrogate loss (một số thực) của một token, xem slide 43–44 và 61.

    ratio là số hữu hạn không âm, adv hữu hạn có thể âm. Hai epsilon
    hữu hạn không âm, eps_high=None dùng eps_low. Ngoài miền hoặc bool
    gây ValueError. Clip ratio vào [1 - eps_low, 1 + eps_high], tính cả
    ratio * adv và clipped_ratio * adv, lấy min rồi đổi dấu. Ví dụ ratio=1.25,
    adv=1 với biên mặc định cho -1.2. Ratio=0.75, adv=-1 cho 0.8.
    """
    # Pseudo-code
    # 1. Kiểm tra miền -> ValueError. eps_high None -> dùng eps_low.
    # 2. clipped = clamp(ratio, 1 - eps_low, 1 + eps_high)
    # 3. return -min(ratio * adv, clipped * adv)
    if isinstance(ratio, bool) or not isinstance(ratio, (int, float)) or not math.isfinite(ratio) or ratio < 0.0:
        raise ValueError("ratio phải là số hữu hạn không âm.")
    if isinstance(adv, bool) or not isinstance(adv, (int, float)) or not math.isfinite(adv):
        raise ValueError("adv phải là số hữu hạn.")
    if isinstance(eps_low, bool) or not isinstance(eps_low, (int, float)) or not math.isfinite(eps_low) or eps_low < 0.0:
        raise ValueError("eps_low phải là số hữu hạn không âm.")

    if eps_high is None:
        eps_hi = float(eps_low)
    else:
        if isinstance(eps_high, bool) or not isinstance(eps_high, (int, float)) or not math.isfinite(eps_high) or eps_high < 0.0:
            raise ValueError("eps_high phải là số hữu hạn không âm hoặc None.")
        eps_hi = float(eps_high)

    r = float(ratio)
    a = float(adv)
    clipped = min(max(r, 1.0 - float(eps_low)), 1.0 + eps_hi)
    return float(-min(r * a, clipped * a))


def aggregate_loss(per_token: list[list[float]], mask: list[list[int]], loss_type: str) -> float:
    """Trả loss gộp trên một batch, xem slide 56 và 63.

    Hai list lồng nhau phải trùng kích thước theo từng hàng, token loss
    là số hữu hạn và mask là int 0 hoặc 1. Dữ liệu sai hoặc loss_type
    ngoài grpo và dapo gây ValueError. Chỉ lấy token mask=1.
    grpo lấy trung bình token được giữ của từng completion rồi trung
    bình đều các completion, kể cả completion rỗng hoặc toàn mask 0
    có giá trị 0. dapo chia tổng loss được giữ cho tổng số token được
    giữ, hoặc trả 0.0 nếu mẫu số bằng 0. Hai list rỗng trả 0.0.
    Ví dụ [[-1],[1,1,1]] với toàn mask 1 cho GRPO 0.0 và DAPO 0.5.
    """
    # Pseudo-code
    # 1. Kiểm tra hình dạng, kiểu, mask chỉ 0/1, loss_type -> ValueError.
    # 2. kept_i = các token loss của completion i có mask = 1
    # 3. grpo: trung bình mỗi completion (rỗng -> 0), rồi trung bình các completion
    #    dapo: tổng mọi token giữ lại / tổng số token giữ lại (0 token -> 0.0)
    if loss_type not in {"grpo", "dapo"}:
        raise ValueError("loss_type phải là 'grpo' hoặc 'dapo'.")
    if not isinstance(per_token, list) or not isinstance(mask, list) or len(per_token) != len(mask):
        raise ValueError("per_token và mask phải là hai list cùng độ dài.")

    kept_rows: list[list[float]] = []
    for t_row, m_row in zip(per_token, mask):
        if not isinstance(t_row, list) or not isinstance(m_row, list) or len(t_row) != len(m_row):
            raise ValueError("Mỗi hàng của per_token và mask phải là list cùng độ dài.")
        kept: list[float] = []
        for t, m in zip(t_row, m_row):
            if isinstance(t, bool) or not isinstance(t, (int, float)) or not math.isfinite(t):
                raise ValueError("Mỗi token loss phải là số hữu hạn.")
            if isinstance(m, bool) or not isinstance(m, int) or m not in (0, 1):
                raise ValueError("Mỗi phần tử mask phải là int 0 hoặc 1.")
            if m == 1:
                kept.append(float(t))
        kept_rows.append(kept)

    if not kept_rows:
        return 0.0

    if loss_type == "grpo":
        seq_means = [sum(kept) / len(kept) if kept else 0.0 for kept in kept_rows]
        return float(sum(seq_means) / len(seq_means))

    total_loss = sum(sum(kept) for kept in kept_rows)
    total_tokens = sum(len(kept) for kept in kept_rows)
    if total_tokens == 0:
        return 0.0
    return float(total_loss / total_tokens)
