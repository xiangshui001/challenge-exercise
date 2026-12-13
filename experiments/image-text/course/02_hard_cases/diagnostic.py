"""Descriptive tests on saved scores. Run from the extracted package."""
import json
from pathlib import Path


def diagnose(root):
    audit = json.loads((root / "audit-codes.json").read_bytes())
    judgments = {row["id"]: row["judgments"] for row in audit}
    rows = [json.loads(line) for line in (root / "new_fp32.jsonl").read_bytes().splitlines()]
    swaps = [row for row in rows if row["cat"] == "swap_obj"]
    focus = [row for row in swaps if judgments.get(row["id"], [None] * 3)[2] == "C"]
    out = {}
    for name, group in [("all", rows), ("swap_obj", swaps), ("conflict16", focus)]:
        record = dict(n=len(group), foil_prefers_original=0, supported_references=0,
                      supported_losing_pairs=0, images_with_supported_reference=0,
                      images_with_supported_loss=0, ties_among_supported_losses=0)
        for row in group:
            scores = row["scores"]
            first, second, foil = scores["original"]
            record["foil_prefers_original"] += all(foil > scores[f"wrong{i}"][2] for i in (1, 2, 3))
            supported = [value for grade, value in zip(judgments.get(row["id"], []), (first, second))
                         if grade == "S"]
            record["supported_references"] += len(supported)
            record["supported_losing_pairs"] += sum(value <= foil for value in supported)
            record["images_with_supported_reference"] += bool(supported)
            record["images_with_supported_loss"] += any(value <= foil for value in supported)
            record["ties_among_supported_losses"] += sum(value == foil for value in supported)
        out[name] = record
    return out


if __name__ == "__main__":
    print(json.dumps(diagnose(Path(__file__).resolve().parent), indent=2))
