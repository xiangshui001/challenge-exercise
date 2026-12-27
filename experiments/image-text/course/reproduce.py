"""Rebuild reported metrics using frozen predictions; no model downloads or GPU."""
from pathlib import Path
import csv
import importlib.util
import json
import subprocess
import sys
import io
import zipfile

ROOT = Path(__file__).resolve().parent

def check_json(directory, program, expected):
    directory = ROOT / directory
    output = subprocess.check_output([sys.executable, "-B", "-X", "utf8", program], cwd=directory)
    computed = json.loads(output)
    if computed != json.loads((directory / expected).read_bytes()):
        raise ValueError(f"{program} does not reproduce {expected}")
    return computed

def main():
    if not __debug__ or "PYTHONOPTIMIZE" in __import__("os").environ:
        raise RuntimeError("Please use Python without optimization so all validation checks run.")
    retrieval = ROOT / "01_retrieval"
    spec = importlib.util.spec_from_file_location("check_retrieval", retrieval/"verify.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    with io.BytesIO() as archive:
        with zipfile.ZipFile(archive, "w") as out:
            for name in ["positive-ranks.csv","test-metrics.json","paired-changes.json","protocol.json"]:
                out.write(retrieval/name, name)
        module.verify(archive)
    with (retrieval/"positive-ranks.csv").open(encoding="utf-8",newline="") as source:
        ranks=[r for r in csv.DictReader(source) if r["direction"]=="t2i"]
    print("Flickr30K T2I R@10 (CLIP, SigLIP 2):",*[sum(int(r[m])<=10 for r in ranks) for m in ("B0","B1")],"/",len(ranks))
    hard=check_json("02_hard_cases","analyze.py","summary.json")
    print("SugarCrepe++ rank (SigLIP 2):",hard["subsets"]["all"]["rank"]["sig2"]["both"],"/ 150")
    check_json("03_training","analyze.py","summary.json")
    spatial=check_json("04_spatial","recalculate.py","expected.json")
    runs=spatial["general"]["runs"]
    for seed in (41,42,43):
        print("Held-out left/right, A and B, seed",seed,":",*[runs[f"{m}-{seed}"]["space"]["rank"] for m in ("A","B")],"/ 96")
    for axis in ("vsr","vertical"):
        arms=spatial[axis]["arms"]
        print(axis,"global/local:",*[f"{arms[m]['k']}/{arms[m]['n']}" for m in ("contrast","local")])
    print("PASS: all four experiment modules verified.")

if __name__ == "__main__":
    main()
