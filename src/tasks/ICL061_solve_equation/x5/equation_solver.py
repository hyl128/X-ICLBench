"""Task-level arithmetic oracle; no simulator imports."""

OPS = ("plus", "minus", "multiplication", "division")


def calculate(a, op, b):
    if op == "plus":
        return a + b
    if op == "minus":
        return a - b if a >= b else None
    if op == "multiplication":
        return a * b
    if op == "division":
        return a // b if b and a % b == 0 else None
    return None


def solve(layout):
    objects = {o["label"]: o for items in layout["Rigid"].values() for o in items}
    pads = {o["label"] for o in layout["Geometry"]["cube_cushion"]}
    required = {0, 1, 2, 4} | ({5} if "mat5" in pads else set())
    missing = sorted(i for i in required if f"t{i}" not in objects)
    if len(missing) != 1:
        raise ValueError("Exactly one equation token must be missing")
    slot = missing[0]

    def value(item):
        return item["category_idx"] % 10 if item["category"] == "number" else item["category"]

    values = {i: value(objects[f"t{i}"]) for i in required if i != slot}
    candidates = []
    for name, item in objects.items():
        if not (name.startswith("num_") or name in OPS):
            continue
        v = value(item)
        if (slot == 1) != (v in OPS):
            continue
        trial = {**values, slot: v}
        answer = trial[4] * 10 + trial[5] if 5 in trial else trial[4]
        if calculate(trial[0], trial[1], trial[2]) == answer:
            candidates.append(name)
    if not candidates:
        raise ValueError("No available candidate completes the equation")
    return {
        "missing_slot": slot,
        "missing_mat": f"mat{slot}",
        "candidate_labels": sorted(candidates),
        "known_values": values,
    }
