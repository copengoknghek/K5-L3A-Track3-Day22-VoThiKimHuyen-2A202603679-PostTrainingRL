"""Split tasks and calibrate offline group sampling."""
import json
import math
from rlvr.prompting import prompt_hash

def expr_fingerprint(expr: str) -> str:
    """Trả biểu thức chuẩn hóa dưới dạng chuỗi, xem slide 88.

    Nhận chuỗi gồm literal số nguyên thập phân ASCII, dấu âm liền trước
    literal, phép nhị phân +, - và *, ngoặc tròn và khoảng trắng. Áp thứ tự
    ưu tiên thông thường, kết hợp trái (left-associative). Chuẩn hóa literal qua giá trị nguyên.
    Bao mỗi nút nhị phân bằng ngoặc, bỏ khoảng trắng, sắp từ điển hai chuỗi
    con đã chuẩn hóa với + và *, giữ thứ tự với -. Giữ nguyên cấu trúc cây
    và không rút gọn giá trị. Chuỗi sai cú pháp hoặc toán tử ngoài miền
    gây ValueError, đối số không phải str gây TypeError.
    Ví dụ 3*(4+7) và (7+4)*3 đều cho ((4+7)*3).
    """
    # Pseudo-code
    # 1. Kiểm tra kiểu: không phải str -> TypeError.
    # 2. Parse expr thành cây (tự viết parser, hoặc dùng ast.parse(mode="eval") rồi
    #    chỉ cho phép: số nguyên, dấu trừ một ngôi trước số, +, -, *). Sai -> ValueError.
    # 3. canonical(node):
    #        lá số   -> str(int(giá trị))
    #        nút op  -> left, right = canonical(con trái), canonical(con phải)
    #                   nếu op là + hoặc *: sắp (left, right) theo thứ tự từ điển
    #                   trả "(" + left + op + right + ")"
    # 4. return canonical(gốc)
    if not isinstance(expr, str):
        raise TypeError("expr phải là chuỗi (str).")

    n = len(expr)
    pos = 0

    def skip_ws() -> None:
        nonlocal pos
        while pos < n and expr[pos].isspace():
            pos += 1

    def parse_expr() -> str:
        nonlocal pos
        left = parse_term()
        while True:
            skip_ws()
            if pos < n and expr[pos] in "+-":
                op = expr[pos]
                pos += 1
                right = parse_term()
                if op == "+":
                    a, b = sorted((left, right))
                    left = f"({a}+{b})"
                else:
                    left = f"({left}-{right})"
            else:
                break
        return left

    def parse_term() -> str:
        nonlocal pos
        left = parse_factor()
        while True:
            skip_ws()
            if pos < n and expr[pos] == "*":
                pos += 1
                right = parse_factor()
                a, b = sorted((left, right))
                left = f"({a}*{b})"
            else:
                break
        return left

    def parse_factor() -> str:
        nonlocal pos
        skip_ws()
        if pos >= n:
            raise ValueError("Biểu thức kết thúc đột ngột.")
        if expr[pos] == "(":
            pos += 1
            val = parse_expr()
            skip_ws()
            if pos >= n or expr[pos] != ")":
                raise ValueError("Thiếu dấu ngoặc đóng ')'.")
            pos += 1
            return val

        start = pos
        if expr[pos] == "-":
            pos += 1
        digit_start = pos
        while pos < n and "0" <= expr[pos] <= "9":
            pos += 1
        if pos == digit_start:
            raise ValueError(f"Ký tự không hợp lệ tại vị trí {start}: {expr!r}")
        return str(int(expr[start:pos]))

    result = parse_expr()
    skip_ws()
    if pos != n:
        raise ValueError(f"Ký tự dư thừa tại vị trí {pos}: {expr!r}")
    return result


def build_splits(rows: list[dict], heldout_families: tuple[str, ...]) -> dict[str, list[dict]]:
    """Chia bài theo họ và loại trùng, xem slide 88 và 95.

    Mỗi dict có id và family là str khác rỗng, expr là chuỗi biểu thức,
    prompt là danh sách message và split thuộc train_pool, dev, heldout.
    Trả ba khóa theo thứ tự train_pool, dev, heldout, kể cả split rỗng.
    Họ trong heldout_families luôn vào heldout. Họ khác phải có split
    train_pool hoặc dev. Dữ liệu sai cấu trúc hoặc split sai gây ValueError.
    Duyệt theo id tăng dần. Nếu trùng id, prompt SHA-256 hoặc fingerprint
    với bài đã giữ ở bất kỳ split nào, bỏ bài sau. Với cùng id, ưu tiên
    heldout rồi dev rồi train_pool, sau đó sắp tăng theo JSON chuẩn của cả
    dòng (ensure_ascii=False, sort_keys=True). Bài trả về giữ nguyên các
    trường, gồm cả trường split đầu vào. Không sửa rows.
    Ví dụ hai dòng train có expr 3*4 và 4*3, id a1 và a2, giữ a1.
    """
    # Pseudo-code
    # 1. Kiểm tra từng dòng (id, family, expr, prompt, split) -> ValueError nếu sai.
    # 2. Duyệt rows theo id tăng dần (quy tắc tie-break khi trùng id: xem docstring).
    # 3. Giữ ba tập đã thấy: id, prompt_hash(prompt) (import từ rlvr.prompting),
    #    expr_fingerprint(expr). Trùng bất kỳ tập nào -> bỏ dòng.
    # 4. split = "heldout" nếu family thuộc heldout_families, ngược lại dùng split
    #    gốc (phải là train_pool hoặc dev).
    # 5. return {"train_pool": [...], "dev": [...], "heldout": [...]}
    if isinstance(rows, (str, bytes, dict)):
        raise ValueError("rows phải là danh sách các dòng dữ liệu.")
    if isinstance(heldout_families, (str, bytes)):
        raise ValueError("heldout_families phải là tập/tuple các tên họ.")

    heldout_set = set()
    try:
        for fam in heldout_families:
            if not isinstance(fam, str) or not fam.strip():
                raise ValueError("Tên họ trong heldout_families phải là chuỗi khác rỗng.")
            heldout_set.add(fam)
    except TypeError as exc:
        raise ValueError("heldout_families không hợp lệ.") from exc

    valid_splits = {"train_pool", "dev", "heldout"}
    split_priority = {"heldout": 0, "dev": 1, "train_pool": 2}
    prepared = []

    try:
        row_iter = list(rows)
    except TypeError as exc:
        raise ValueError("rows không thể duyệt được.") from exc

    for row in row_iter:
        if not isinstance(row, dict):
            raise ValueError("Mỗi dòng phải là dict.")

        task_id = row.get("id")
        family = row.get("family")
        expr = row.get("expr")
        prompt = row.get("prompt")
        split = row.get("split")

        if not isinstance(task_id, str) or not task_id.strip():
            raise ValueError("id phải là chuỗi khác rỗng.")
        if not isinstance(family, str) or not family.strip():
            raise ValueError("family phải là chuỗi khác rỗng.")
        if not isinstance(expr, str):
            raise ValueError("expr phải là chuỗi.")
        if not isinstance(prompt, list) or len(prompt) == 0 or not all(isinstance(m, dict) for m in prompt):
            raise ValueError("prompt phải là danh sách message (dict) khác rỗng.")
        if split not in valid_splits:
            raise ValueError(f"split không hợp lệ: {split!r}")

        if family in heldout_set:
            target_split = "heldout"
        else:
            if split == "heldout":
                raise ValueError(f"Họ {family!r} không thuộc heldout_families nhưng có split='heldout'.")
            target_split = split

        fp = expr_fingerprint(expr)
        try:
            p_hash = prompt_hash(prompt)
            canonical_json = json.dumps(row, ensure_ascii=False, sort_keys=True)
        except (TypeError, ValueError) as exc:
            raise ValueError("Dòng dữ liệu không thể tuần tự hóa JSON.") from exc

        sort_key = (task_id, split_priority[target_split], canonical_json)
        prepared.append((sort_key, target_split, row, task_id, p_hash, fp))

    prepared.sort(key=lambda item: item[0])

    splits: dict[str, list[dict]] = {"train_pool": [], "dev": [], "heldout": []}
    seen_ids: set[str] = set()
    seen_prompts: set[str] = set()
    seen_fps: set[str] = set()

    for _, target_split, row, task_id, p_hash, fp in prepared:
        if task_id in seen_ids or p_hash in seen_prompts or fp in seen_fps:
            continue
        seen_ids.add(task_id)
        seen_prompts.add(p_hash)
        seen_fps.add(fp)
        splits[target_split].append(row)

    return splits


def zero_std_prob(p: float, G: int) -> float:
    """Trả xác suất cả nhóm là zero-std (mọi completion cùng reward), xem slide 57 và 62.

    p là số hữu hạn trong [0, 1], G là int ít nhất 1. Từ chối bool hoặc
    dữ liệu ngoài miền bằng ValueError. Giả định G lượt Bernoulli độc lập
    có cùng p. Trả float là xác suất toàn đúng cộng xác suất toàn sai.
    p bằng 0 hoặc 1, hoặc G bằng 1, cho 1.0. Với p=0.5 và G=8, trả 0.0078125.
    """
    # Pseudo-code
    # 1. Kiểm tra miền của p và G -> ValueError.
    # 2. return P(cả G mẫu đúng) + P(cả G mẫu sai)
    if isinstance(p, bool) or not isinstance(p, (int, float)):
        raise ValueError("p phải là số thực trong [0, 1].")
    if not math.isfinite(p) or not (0.0 <= p <= 1.0):
        raise ValueError("p phải hữu hạn và nằm trong [0, 1].")
    if isinstance(G, bool) or not isinstance(G, int) or G < 1:
        raise ValueError("G phải là số nguyên >= 1.")

    if G == 1:
        return 1.0
    p_float = float(p)
    return float((p_float ** G) + ((1.0 - p_float) ** G))


def _validate_passrates(passrates: list[dict]) -> list[dict]:
    """Kiểm tra định dạng bảng passrates dùng chung cho select_training_ids và predict_zero_std."""
    if isinstance(passrates, (str, bytes, dict)):
        raise ValueError("passrates phải là danh sách dict.")
    try:
        rows = list(passrates)
    except TypeError as exc:
        raise ValueError("passrates không hợp lệ.") from exc

    seen_ids: set[str] = set()
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Mỗi dòng trong passrates phải là dict.")
        task_id = row.get("id")
        family = row.get("family")
        c = row.get("c")

        if not isinstance(task_id, str) or not task_id.strip():
            raise ValueError("id phải là chuỗi khác rỗng.")
        if task_id in seen_ids:
            raise ValueError(f"Trùng ID trong passrates: {task_id!r}")
        seen_ids.add(task_id)

        if not isinstance(family, str) or not family.strip():
            raise ValueError("family phải là chuỗi khác rỗng.")
        if isinstance(c, bool) or not isinstance(c, int) or not (0 <= c <= 8):
            raise ValueError(f"c phải là số nguyên trong [0, 8], nhận {c!r}.")
        if "n" in row:
            row_n = row["n"]
            if isinstance(row_n, bool) or not isinstance(row_n, int) or row_n != 8:
                raise ValueError(f"Trường n nếu có phải bằng 8, nhận {row_n!r}.")
    return rows

def select_training_ids(passrates: list[dict], n: int = 240, lo: int = 1, hi: int = 7,
                        per_family: bool = True) -> list[str]:
    """Chọn danh sách ID train DAPO, xem slide 62 và 95.

    Mỗi dòng có id duy nhất và family khác rỗng (str), c là int từ 0
    đến 8; trường "n" của dòng, nếu có, phải bằng 8. Tham số n (số ID cần
    lấy) là int không âm,
    lo và hi là int thỏa 0 ≤ lo ≤ hi ≤ 8, per_family là bool. Giá trị
    bool không hợp lệ ở các trường số nguyên. Dữ liệu sai, ID trùng hoặc
    số dòng đủ điều kiện nhỏ hơn n gây ValueError. n=0 trả danh sách rỗng.
    Giữ lo ≤ c ≤ hi, xếp tăng theo (abs(c-4), id). Nếu per_family=True,
    duyệt luân phiên (round-robin) các họ theo tên tăng dần, lấy một ID đứng đầu mỗi họ
    trong mỗi vòng, bỏ qua họ đã hết. Giữ thứ tự lấy trong kết quả.
    Ví dụ họ a có a1 c=5 và a2 c=4, họ b có b1 c=1 và b2 c=4.
    Với n=4 và cân bằng theo họ, trả [a2, b2, a1, b1].
    """
    # Pseudo-code
    # 1. Kiểm tra miền tham số và từng dòng -> ValueError.
    # 2. eligible = các dòng có lo <= c <= hi, sắp theo (abs(c - 4), id).
    #    Ít hơn n dòng -> ValueError.
    # 3. Nếu per_family=False: lấy n id đầu của eligible.
    # 4. Ngược lại: gom eligible theo family; mỗi vòng duyệt family theo tên,
    #    lấy id kế tiếp của family đó (bỏ family đã hết), đến khi đủ n.
    if isinstance(n, bool) or not isinstance(n, int) or n < 0:
        raise ValueError("n phải là số nguyên không âm.")
    if isinstance(lo, bool) or not isinstance(lo, int):
        raise ValueError("lo phải là số nguyên.")
    if isinstance(hi, bool) or not isinstance(hi, int):
        raise ValueError("hi phải là số nguyên.")
    if not (0 <= lo <= hi <= 8):
        raise ValueError("Phải thỏa 0 <= lo <= hi <= 8.")
    if not isinstance(per_family, bool):
        raise ValueError("per_family phải là bool.")

    rows = _validate_passrates(passrates)
    if n == 0:
        return []

    eligible = [row for row in rows if lo <= row["c"] <= hi]
    if len(eligible) < n:
        raise ValueError(f"Chỉ có {len(eligible)} bài đủ điều kiện, nhỏ hơn n={n}.")

    eligible.sort(key=lambda row: (abs(row["c"] - 4), row["id"]))

    if not per_family:
        return [row["id"] for row in eligible[:n]]

    groups: dict[str, list[str]] = {}
    for row in eligible:
        groups.setdefault(row["family"], []).append(row["id"])

    family_names = sorted(groups)
    indices = {fam: 0 for fam in family_names}
    selected: list[str] = []

    while len(selected) < n:
        progressed = False
        for fam in family_names:
            idx = indices[fam]
            if idx < len(groups[fam]):
                selected.append(groups[fam][idx])
                indices[fam] = idx + 1
                progressed = True
                if len(selected) == n:
                    break
        if not progressed:
            break

    return selected


def predict_zero_std(passrates: list[dict], ids: list[str], G: int = 8) -> float:
    """Trả trung bình dự đoán zero-std theo ID, xem slide 57.

    Dùng id, family, c và n tùy chọn như select_training_ids, G như
    zero_std_prob. Chuyển c thành p=c/8 và gán cùng trọng số cho mỗi ID
    được yêu cầu. ID thiếu, ID lặp trong bất kỳ đầu vào nào hoặc dữ liệu
    ngoài miền gây ValueError. Danh sách ID rỗng trả 0.0.
    Ví dụ một ID có c=4 với G=8 cho 0.0078125.
    """
    # Pseudo-code
    # 1. Tạo dict id -> c, kiểm id thiếu hoặc lặp -> ValueError.
    # 2. Với mỗi id trong ids: p = c / 8, tính zero_std_prob(p, G).
    # 3. return trung bình (ids rỗng -> 0.0)
    if isinstance(G, bool) or not isinstance(G, int) or G < 1:
        raise ValueError("G phải là số nguyên >= 1.")
    if isinstance(ids, (str, bytes, dict)):
        raise ValueError("ids phải là danh sách chuỗi ID.")

    rows = _validate_passrates(passrates)
    by_id = {row["id"]: row["c"] for row in rows}

    try:
        id_list = list(ids)
    except TypeError as exc:
        raise ValueError("ids không hợp lệ.") from exc

    seen_req: set[str] = set()
    probs: list[float] = []
    for task_id in id_list:
        if not isinstance(task_id, str) or not task_id.strip():
            raise ValueError("Mỗi ID trong ids phải là chuỗi khác rỗng.")
        if task_id in seen_req:
            raise ValueError(f"ID bị lặp trong ids: {task_id!r}")
        if task_id not in by_id:
            raise ValueError(f"Không tìm thấy ID {task_id!r} trong passrates.")
        seen_req.add(task_id)
        probs.append(zero_std_prob(by_id[task_id] / 8.0, G))

    if not probs:
        return 0.0
    return sum(probs) / len(probs)
