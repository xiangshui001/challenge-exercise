"""Prepare a small, image-disjoint oracle-box pilot from official GQA scene graphs."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import random
import sys
from urllib.request import urlopen
from zipfile import ZipFile

SPATIAL = {"left of", "right of", "above", "below", "under", "on", "behind", "in front of", "next to", "near"}
ACTION = {"holding", "carrying", "wearing", "riding", "looking at", "eating", "drinking", "pulling", "pushing", "throwing", "catching", "feeding", "walking on", "sitting on", "standing on"}
HELD = {("holding", "on"), ("wearing", "near"), ("riding", "on"), ("holding", "left of"), ("wearing", "on")}
ROOT = Path("data")
LIMITS = {"train": 768, "val": 128, "test": 320}


def graph_rows(graphs, split, metadata, ontology, *, held_only=False):
    rng = random.Random({"train": 137, "val": 473, "test": 311}[split])
    ids = sorted(graphs)
    rng.shuffle(ids)
    rows = []
    for image_id in ids:
        if not image_id.isdigit() or (metadata and (image_id not in metadata or metadata[image_id]["coco_id"] is not None)):
            continue
        if split != "test" and ((int(image_id) % 8 == 0) != (split == "val")):
            continue
        g = graphs[image_id]
        width, height = g["width"], g["height"]
        objects = []
        for oid, obj in g["objects"].items():
            if obj["name"] not in ontology:
                continue
            x, y, w, h = (obj[k] for k in ("x", "y", "w", "h"))
            box = [max(x / width, 0), max(y / height, 0), min((x + w) / width, 1), min((y + h) / height, 1)]
            if box[2] - box[0] >= .018 and box[3] - box[1] >= .018:
                objects.append((oid, box, obj))
        rng.shuffle(objects)
        objects = objects[:32]
        lookup = {oid: k for k, (oid, _, _) in enumerate(objects)}
        edges = sorted({(a, rel["name"], lookup[rel["object"]])
                        for a, (_, _, obj) in enumerate(objects) for rel in obj["relations"]
                        if rel["name"] in SPATIAL | ACTION and rel["object"] in lookup and lookup[rel["object"]] != a})
        if len(objects) < 3 or not edges:
            continue
        chains = [(a, b) for a in edges for b in edges
                  if a[2] == b[0] and a[0] != b[2] and a[1] != b[1]]
        if split != "test":
            chains = [(a, b) for a, b in chains if (a[1], b[1]) not in HELD]
        preferred = [(a, b) for a, b in chains if (a[1], b[1]) in HELD]
        if held_only and not preferred:
            continue
        eligible = [e for e in edges if e[1] in ACTION] or edges
        mode = len(rows) % 4
        if preferred and split == "test":
            selected = list(rng.choice(preferred))
        elif chains and mode in (0, 1):
            selected = list(rng.choice(chains))
        else:
            target = ACTION if mode in (0, 2) else SPATIAL
            selected = [rng.choice([e for e in edges if e[1] in target] or eligible)]
        names = [o["name"] for _, _, o in objects]
        a, pred, b = selected[0]
        inverse = {"left of": "right of", "right of": "left of", "above": "below", "below": "above",
                   "under": "on", "on": "under", "behind": "in front of", "in front of": "behind"}
        asymmetric = pred in ACTION | inverse.keys()
        reverse_caption_present = any(p == pred and names[i] == names[b] and names[j] == names[a] for i,p,j in edges)
        rows.append(dict(id=image_id, split=split, boxes=[box for _, box, _ in objects],
                         names=names, attributes=[obj["attributes"] for _, _, obj in objects],
                         object_ids=list(lookup), edges=selected, all_edges=edges,
                         held_pair=len(selected) == 2 and (selected[0][1], selected[1][1]) in HELD,
                         same_class_distractor=any(names.count(names[i]) > 1 for i in (a,b)),
                         reverse_caption=asymmetric and names[a] != names[b] and not reverse_caption_present,
                         width=width, height=height,
                         url=metadata.get(image_id, {}).get("url", "").replace("http:", "https:")))
        if len(rows) == (144 if held_only else LIMITS[split] * 3):
            break
    return rows


def plan(archive, vg_archive):
    metadata = {}
    if vg_archive != "-":
        if str(vg_archive).endswith(".zip"):
            with ZipFile(vg_archive) as z:
                metadata = {str(v["image_id"]): v for v in json.loads(z.read(z.namelist()[0]))}
        else:
            metadata = {str(v["image_id"]): v for v in json.loads(Path(vg_archive).read_bytes())}
    with ZipFile(archive) as z:
        source = json.loads(z.read("train_sceneGraphs.json"))
        ontology = {o["name"] for k, g in source.items() if int(k) % 8 != 0 for o in g["objects"].values()}
        result = graph_rows(source, "train", metadata, ontology) + graph_rows(source, "val", metadata, ontology)
        del source
        result += graph_rows(json.loads(z.read("val_sceneGraphs.json")), "test", metadata, ontology)
    print(Counter(row["split"] for row in result), flush=True)
    ROOT.mkdir(exist_ok=True)
    (ROOT / "plan.json").write_text(json.dumps(result), encoding="utf-8")
    (ROOT / "ontology.json").write_text(json.dumps(sorted(ontology)), encoding="utf-8")


def fetch(row):
    from PIL import Image
    from io import BytesIO
    image_id = row["id"]
    path = ROOT / "images" / f"{image_id}.jpg"
    urls = [f"https://cs.stanford.edu/people/rak248/{folder}/{image_id}.jpg"
            for folder in ("VG_100K_2", "VG_100K")]
    if row["url"] and "stanford.edu" in row["url"]:
        urls.insert(0, row["url"])
    if path.exists():
        blob = path.read_bytes()
    else:
        blob = None
        for url in dict.fromkeys(urls):
            try:
                with urlopen(url, timeout=9) as response:
                    blob = response.read()
                with Image.open(BytesIO(blob)) as im:
                    im.verify()
                break
            except (OSError, ValueError):
                blob = None
        if not blob:
            return None
    try:
        with Image.open(BytesIO(blob)) as im:
            if im.size != (row["width"], row["height"]):
                return None
            pixel_hash = sha256(im.convert("RGB").tobytes()).hexdigest()
    except OSError:
        return None
    if not path.exists():
        path.write_bytes(blob)
    return {**row, "image": path.as_posix(), "image_sha256": sha256(blob).hexdigest(), "pixel_sha256": pixel_hash}


def download():
    (ROOT / "images").mkdir(exist_ok=True)
    data = json.loads((ROOT / "plan.json").read_text(encoding="utf-8"))
    used = set()
    for split, limit in LIMITS.items():
        candidates = [row for row in data if row["split"] == split]
        kept = []
        misses = []
        with ThreadPoolExecutor(max_workers=24) as pool:
            for start in range(0, len(candidates), 48):
                for result, row in zip(pool.map(fetch, candidates[start:start+48]), candidates[start:start+48]):
                    if result and result["pixel_sha256"] not in used and len(kept) < limit:
                        kept.append(result)
                        used.add(result["pixel_sha256"])
                    elif not result:
                        misses.append(row["id"])
                print(split, len(kept), "missing", len(misses), flush=True)
                if len(kept) >= limit:
                    break
        if len(kept) < min(64, limit):
            raise RuntimeError(f"Too few valid images in {split}: {len(kept)}")
        (ROOT / f"{split}.json").write_text(json.dumps(kept), encoding="utf-8")
        (ROOT / f"{split}_missing.json").write_text(json.dumps(misses), encoding="utf-8")


if __name__ == "__main__":
    if sys.argv[1] == "plan":
        plan(*sys.argv[2:])
    else:
        download()
