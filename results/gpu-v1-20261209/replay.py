"""Replay published metrics using anonymized per-item correctness outcomes."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent / "measurements"


def read(name):
    return json.loads((ROOT / name).read_text(encoding="utf-8"))


def check(expected, outcomes, label):
    counts = (sum(outcomes), len(outcomes))
    if counts != (expected["correct"], expected["total"]):
        raise ValueError(f"{label}: recorded counts differ from replay {counts}")


records = read("anonymous_outcomes.json")
gqa = read("metrics.json")
external = read("external_metrics.json")
for tag, metrics in records["gqa"].items():
    for key, flags in metrics.items():
        parts = key.split("/")
        expected = gqa[tag][parts[0]]
        if len(parts) > 1:
            expected = expected[parts[1]]
        check(expected, flags, f"gqa/{tag}/{key}")
for tag, metrics in records["whatsup"].items():
    for key, flags in metrics.items():
        check(external["whatsup"][tag][key], flags, f"whatsup/{tag}/{key}")
for key, flags in records["sugarcrepe_pp"].items():
    check(external["sugarcrepe_pp"][key], flags, f"sugarcrepe_pp/{key}")
if records["gqa"]["B"] != records["gqa"]["C1"]:
    raise ValueError("GQA B/C1 outcomes differ")
print("Published GQA, What'sUp and SugarCrepe++ counts verified.")