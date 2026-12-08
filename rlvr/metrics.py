"""Pass-at-k and paired, family-stratified intervals."""

import math
import random


def pass_at_k(n: int, c: int, k: int) -> float:
    """Trả ước lượng pass@k, xem slide 89–90.

    n, c, k là int, không nhận bool. Đòi 1 ≤ k ≤ n và 0 ≤ c ≤ n,
    ngoài miền gây ValueError. Lấy một trừ xác suất rút k mẫu sai
    không hoàn lại trong n mẫu có c đúng, xác suất đó bằng 0 khi n-c < k.
    Trả float. Ví dụ n=4, c=2, k=2 cho 5/6.
    """
    # Pseudo-code
    # 1. Kiểm tra miền -> ValueError.
    # 2. Nếu n - c < k: return 1.0
    # 3. return 1 - C(n - c, k) / C(n, k)      (math.comb)
    for val in (n, c, k):
        if isinstance(val, bool) or not isinstance(val, int):
            raise ValueError("n, c, k phải là int (không nhận bool).")
    if not (1 <= k <= n) or not (0 <= c <= n):
        raise ValueError("Phải thỏa 1 <= k <= n và 0 <= c <= n.")
    if n - c < k:
        return 1.0
    return float(1.0 - math.comb(n - c, k) / math.comb(n, k))


def paired_bootstrap(a: dict[str, float], b: dict[str, float], families: dict[str, str],
                     iters: int = 2000, seed: int = 2209) -> tuple[float, float, float]:
    """Trả (mean(a-b), lo 95%, hi 95%), xem slide 90 và 93.

    Ba dict phải có cùng tập ID str khác rỗng và ít nhất một ID. a và b
    chứa số hữu hạn, families chứa tên họ str khác rỗng. iters là int
    dương, seed là int, không nhận bool cho tham số số. Đầu vào sai gây
    ValueError. Sắp họ rồi ID theo thứ tự từ điển. Trong mỗi vòng, từ
    cùng một random.Random(seed), mỗi họ m ID lấy m lần với hoàn lại
    bằng randrange(m), dùng cùng ID cho a và b. Tính trung bình delta
    trên toàn bộ ID đã lấy, nên họ góp theo số ID của nó. Điểm ước lượng
    dùng toàn bộ cặp gốc, không lấy trung bình các vòng.
    Sắp các trung bình vòng, dùng chỉ số zero-based ceil(p*iters)-1 với
    p=0.025 và 0.975, không nội suy hay làm tròn giá trị trả về. Với
    2000 vòng, chỉ số là 49 và 1949. Nếu mọi delta là 0.25, cả ba số
    trả về đều bằng 0.25, kể cả họ một phần tử.
    """
    # Pseudo-code
    # 1. Kiểm tra ba dict cùng tập id, iters, seed -> ValueError.
    # 2. delta[id] = a[id] - b[id]; gom delta theo family (family và id đều sắp tăng).
    # 3. rng = random.Random(seed)
    # 4. Lặp iters vòng: trong mỗi family có m id, rút m lần rng.randrange(m)
    #    (có hoàn lại); trung bình mọi delta đã rút -> một giá trị của vòng.
    # 5. Sắp các giá trị vòng; lo, hi = phần tử thứ ceil(p * iters) - 1, p = 0.025 và 0.975.
    # 6. return (trung bình delta gốc, lo, hi)
    if not isinstance(a, dict) or not isinstance(b, dict) or not isinstance(families, dict):
        raise ValueError("a, b, families phải là dict.")
    if isinstance(iters, bool) or not isinstance(iters, int) or iters < 1:
        raise ValueError("iters phải là int dương.")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed phải là int.")
    if not a or set(a.keys()) != set(b.keys()) or set(a.keys()) != set(families.keys()):
        raise ValueError("a, b, families phải có cùng tập ID khác rỗng.")

    by_family: dict[str, list[str]] = {}
    for task_id in a:
        if not isinstance(task_id, str) or not task_id.strip():
            raise ValueError("ID phải là chuỗi khác rỗng.")
        va, vb, fam = a[task_id], b[task_id], families[task_id]
        if isinstance(va, bool) or not isinstance(va, (int, float)) or not math.isfinite(va):
            raise ValueError("Giá trị trong a phải là số hữu hạn.")
        if isinstance(vb, bool) or not isinstance(vb, (int, float)) or not math.isfinite(vb):
            raise ValueError("Giá trị trong b phải là số hữu hạn.")
        if not isinstance(fam, str) or not fam.strip():
            raise ValueError("Tên họ trong families phải là chuỗi khác rỗng.")
        by_family.setdefault(fam, []).append(task_id)

    family_deltas = [
        [float(a[task_id]) - float(b[task_id]) for task_id in sorted(task_ids)]
        for _, task_ids in sorted(by_family.items())
    ]

    total_ids = len(a)
    point = sum(delta for group in family_deltas for delta in group) / total_ids

    rng = random.Random(seed)
    boot_means: list[float] = []
    for _ in range(iters):
        total = 0.0
        for group in family_deltas:
            m = len(group)
            for _ in range(m):
                total += group[rng.randrange(m)]
        boot_means.append(total / total_ids)

    boot_means.sort()
    lo_idx = max(0, math.ceil(0.025 * iters) - 1)
    hi_idx = min(iters - 1, math.ceil(0.975 * iters) - 1)
    return (float(point), float(boot_means[lo_idx]), float(boot_means[hi_idx]))


def summarize(rows: list[dict], k_list=(1, 4)) -> dict:
    """Gộp completion đã chấm theo checkpoint và họ, xem slide 87–91.

    Mỗi dòng có checkpoint, family, id là str khác rỗng, sample_idx
    int không âm, greedy/formatted/truncated là bool, correct là int 0
    hoặc 1, length là int không âm. Mỗi cặp checkpoint và id có một họ,
    ít nhất một mẫu thường và đúng một greedy. Không trùng sample_idx
    trong cặp. k_list là dãy int dương duy nhất, k ≤ số mẫu thường của
    mọi cặp. Schema hoặc miền sai gây ValueError. Rows rỗng trả {}.
    Trả dict checkpoint theo thứ tự tên. Mỗi checkpoint có pass_at_<k>
    (trung bình đều pass@k của từng id trên mẫu thường), greedy_accuracy
    (trung bình correct trên greedy), format_rate, truncation_rate và
    mean_length (trung bình đều trên mọi dòng gồm greedy), và by_family.
    by_family sắp theo tên họ và dùng các khóa số tương tự trên mỗi họ.
    Không làm tròn. Ví dụ bốn mẫu thường, hai correct, một greedy đúng
    có pass_at_1=0.5, pass_at_4=1.0 và greedy_accuracy=1.0.
    """
    # Pseudo-code
    # 1. Kiểm tra schema và miền -> ValueError. rows rỗng -> {}.
    # 2. Gom rows theo checkpoint. Với mỗi checkpoint (và với mỗi family trong by_family):
    #        pass_at_k: với mỗi id, n = số mẫu thường (greedy=False), c = số đúng;
    #                   trung bình pass_at_k(n, c, k) trên các id
    #        greedy_accuracy: trung bình correct trên các dòng greedy
    #        format_rate, truncation_rate, mean_length: trung bình trên mọi dòng
    if isinstance(k_list, (str, bytes, dict)):
        raise ValueError("k_list phải là dãy các int dương duy nhất.")
    try:
        k_vals = list(k_list)
    except TypeError as exc:
        raise ValueError("k_list không hợp lệ.") from exc

    if not k_vals or len(k_vals) != len(set(k_vals)):
        raise ValueError("k_list phải khác rỗng và không có phần tử trùng.")
    for k in k_vals:
        if isinstance(k, bool) or not isinstance(k, int) or k < 1:
            raise ValueError("Mỗi giá trị k trong k_list phải là int dương.")

    if not isinstance(rows, list):
        raise ValueError("rows phải là list.")
    if not rows:
        return {}

    by_ckpt: dict[str, dict[str, dict]] = {}
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Mỗi dòng phải là dict.")
        ckpt = row.get("checkpoint")
        family = row.get("family")
        task_id = row.get("id")
        sample_idx = row.get("sample_idx")
        greedy = row.get("greedy")
        formatted = row.get("formatted")
        truncated = row.get("truncated")
        correct = row.get("correct")
        length = row.get("length")

        if not isinstance(ckpt, str) or not ckpt.strip():
            raise ValueError("checkpoint phải là chuỗi khác rỗng.")
        if not isinstance(family, str) or not family.strip():
            raise ValueError("family phải là chuỗi khác rỗng.")
        if not isinstance(task_id, str) or not task_id.strip():
            raise ValueError("id phải là chuỗi khác rỗng.")
        if isinstance(sample_idx, bool) or not isinstance(sample_idx, int) or sample_idx < 0:
            raise ValueError("sample_idx phải là int không âm.")
        if not isinstance(greedy, bool) or not isinstance(formatted, bool) or not isinstance(truncated, bool):
            raise ValueError("greedy, formatted, truncated phải là bool.")
        if isinstance(correct, bool) or not isinstance(correct, int) or correct not in (0, 1):
            raise ValueError("correct phải là int 0 hoặc 1.")
        if isinstance(length, bool) or not isinstance(length, int) or length < 0:
            raise ValueError("length phải là int không âm.")

        ckpt_map = by_ckpt.setdefault(ckpt, {})
        entry = ckpt_map.get(task_id)
        if entry is None:
            entry = {"family": family, "seen_idx": set(), "sampled": [], "greedy": [], "all": []}
            ckpt_map[task_id] = entry
        elif entry["family"] != family:
            raise ValueError(f"Cặp ({ckpt!r}, {task_id!r}) thuộc nhiều hơn một họ.")

        if sample_idx in entry["seen_idx"]:
            raise ValueError(f"Trùng sample_idx={sample_idx} ở ({ckpt!r}, {task_id!r}).")
        entry["seen_idx"].add(sample_idx)
        entry["all"].append(row)
        if greedy:
            entry["greedy"].append(row)
        else:
            entry["sampled"].append(row)

    for ckpt, ckpt_map in by_ckpt.items():
        for task_id, entry in ckpt_map.items():
            if len(entry["greedy"]) != 1:
                raise ValueError(f"Cặp ({ckpt!r}, {task_id!r}) phải có đúng 1 dòng greedy.")
            if len(entry["sampled"]) < 1:
                raise ValueError(f"Cặp ({ckpt!r}, {task_id!r}) phải có ít nhất 1 mẫu thường.")
            for k in k_vals:
                if k > len(entry["sampled"]):
                    raise ValueError(f"k={k} vượt quá số mẫu thường ở ({ckpt!r}, {task_id!r}).")

    def _compute_metrics(entries: list[dict]) -> dict:
        all_rows = [r for e in entries for r in e["all"]]
        greedy_rows = [e["greedy"][0] for e in entries]
        result: dict[str, float] = {}
        for k in k_vals:
            result[f"pass_at_{k}"] = sum(
                pass_at_k(len(e["sampled"]), sum(r["correct"] for r in e["sampled"]), k)
                for e in entries
            ) / len(entries)
        result["greedy_accuracy"] = sum(r["correct"] for r in greedy_rows) / len(greedy_rows)
        result["format_rate"] = sum(1.0 if r["formatted"] else 0.0 for r in all_rows) / len(all_rows)
        result["truncation_rate"] = sum(1.0 if r["truncated"] else 0.0 for r in all_rows) / len(all_rows)
        result["mean_length"] = sum(r["length"] for r in all_rows) / len(all_rows)
        return result

    output: dict[str, dict] = {}
    for ckpt in sorted(by_ckpt):
        entries = list(by_ckpt[ckpt].values())
        summary = _compute_metrics(entries)
        fam_groups: dict[str, list[dict]] = {}
        for entry in entries:
            fam_groups.setdefault(entry["family"], []).append(entry)
        summary["by_family"] = {
            fam: _compute_metrics(fam_groups[fam]) for fam in sorted(fam_groups)
        }
        output[ckpt] = summary
    return output
