"""Pre-registered enrichment of rare held-out predicate pairs with real new images."""
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import time
from zipfile import ZipFile
from prepare import graph_rows, fetch

root = Path("data")
with ZipFile(root / "official_sceneGraphs.zip") as archive:
    rows = graph_rows(json.loads(archive.read("val_sceneGraphs.json")), "test", {},
                      set(json.loads((root / "ontology.json").read_bytes())), held_only=True)
deadline = time.monotonic() + 900
while not all((root / f"{s}.json").exists() for s in ("train","val","test")):
    if time.monotonic() > deadline:
        raise TimeoutError("Main dataset preparation did not finish")
    time.sleep(3)
paths = [root / f"{s}.json" for s in ("train","val","test")]
old = [r for path in paths for r in json.loads(path.read_bytes())]
ids, pixels = {r["id"] for r in old}, {r["pixel_sha256"] for r in old}
todo = [r for r in rows if r["id"] not in ids]
added = []
with ThreadPoolExecutor(max_workers=16) as pool:
    for i in range(0,len(todo),24):
        for row in pool.map(fetch,todo[i:i+24]):
            if row and row["pixel_sha256"] not in pixels and len(added)<48:
                row["held_enrichment"] = True
                added.append(row)
                pixels.add(row["pixel_sha256"])
        print("held enrichment",len(added),flush=True)
        if len(added) >= 48:
            break
path = root / "test.json"
original = json.loads(path.read_bytes())
replacement = root / "test.enriched.tmp"
replacement.write_text(json.dumps(original+added),encoding="utf-8")
replacement.replace(path)
