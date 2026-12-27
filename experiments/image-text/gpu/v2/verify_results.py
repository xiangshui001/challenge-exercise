"""Recompute GPU-V2 metrics and diagnose recorded validation outcomes."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys

ROOT=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parent
RUN=ROOT/"run"


def read(path):
    return json.loads(Path(path).read_bytes())


def check(counts, flags):
    flags=list(flags)
    assert (counts["correct"],counts["total"])==(sum(flags),len(flags)),counts


def strict(matrix):
    a,b=matrix
    return a[0]>a[1] and b[1]>b[0] and a[0]>b[0] and b[1]>a[1]


def main():
    lock=read(RUN/"freeze.json")
    for name,expected in lock["files"].items():
        path=Path(name)
        actual=ROOT/"manifests"/path.name if name.startswith("/") else ROOT/path
        assert sha256(actual.read_bytes()).hexdigest()==expected,name
    transfer=read(RUN/"transfer_freeze.json")
    assert sha256((ROOT/"transfer.py").read_bytes()).hexdigest()==transfer["code"]
    for name,expected in transfer["files"].items():
        subfolder="manifests/external" if "/data/external/" in name else "historical"
        assert sha256((ROOT/subfolder/Path(name).name).read_bytes()).hexdigest()==expected,name
    test=read(RUN/"test_metrics.json")
    ext=read(RUN/"transfer_metrics.json")
    for tag,values in test["models"].items():
        for section,stats in values.items():
            rows=read(RUN/f"test_{tag}_{section}.json")
            primary=[r for r in rows if not r["enrichment"]]
            assert all(r["success"]==(r["prediction"] in r["gold"]) for r in rows)
            check(stats["primary"],(r["success"] for r in primary))
            check(stats["exact_original"],(r["prediction"]==r["reference"] for r in primary))
            check(stats["held"],(r["success"] for r in rows if r["held"]))
            check(stats["duplicate_class"],(r["success"] for r in primary if r["possible_duplicate"]))
            assert stats["predicted_identity_collision"]==sum(len(set(r["prediction"]))!=len(r["prediction"]) for r in primary)
    for key,value in test["match"].items():
        tag=("crop_adapted" if key=="adapted" else key+"_native")
        rows=read(RUN/f"test_match_{tag}.json")
        check(value["top1"],(g in p[:1] for r in rows for g,p in zip(r["expected"],r["top5"])))
        check(value["top5"],(g in p[:5] for r in rows for g,p in zip(r["expected"],r["top5"])))
    whats=read(RUN/"test_whatsup.json")
    wpairs=read(RUN/"test_whatsup_2x2.json")
    swaps=read(RUN/"test_role_swap_same_as_v1.json")
    for tag,values in ext["whatsup"].items():
        check(values["image"],(r[tag][0]>max(r[tag][1:]) for r in whats))
        check(values["strict_2x2"],(strict(r[tag]) for r in wpairs))
        check(ext["gqa_role_swap"][tag],(r[tag][0]>r[tag][1] for r in swaps))
    check(ext["gqa_role_swap"]["A"],(r["A"][0]>r["A"][1] for r in swaps))
    check(ext["sugar_color"],(r["scores"][0]>r["scores"][1] for r in read(RUN/"test_sugar_color.json")))
    print("Frozen file hashes and saved GQA, What'sUp and SugarCrepe++ counts verified.")


if __name__=="__main__":
    main()
