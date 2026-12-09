"""Independent external tests with fixed image proposals and no benchmark tuning."""
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
import os
import re
import sys
from tarfile import open as open_tar

import torch
from PIL import Image

from binder import Binder
from gpu_v1 import (COLORS, DEV, PREDICATES, ROOT, RUN, autocast, digest, hardware,
                    image_features, load_encoder, ratio, read, score_caption, strict_pair,
                    text_features, torch_load, verify_frozen, write)

EXT = ROOT / "external"
CACHED_SUGAR = Path(os.environ.get("GPU_V1_SUGAR_DIR", "data/sugarcrepe_pp"))
RELATION = re.compile(r"(?:a|an|the) (.+?) (to the left of|to the right of|under|on) (?:a|an|the) (.+)", re.I)


def signature(path):
    with Image.open(path) as src:
        image = src.convert("RGB")
        pixels = sha256(image.tobytes()).hexdigest()
        thumb = list(image.convert("L").resize((9, 8)).getdata())
        dhash = sum((thumb[i] > thumb[i+1]) << (i - i//9) for i in range(72) if i % 9 < 8)
    return pixels, dhash


def parse_spatial(caption):
    match = RELATION.fullmatch(caption.lower().strip().rstrip("."))
    if match is None:
        raise ValueError(f"Unparsed official caption: {caption}")
    a, p, b = match.groups()
    return a, p.removeprefix("to the "), b


def parse_colors(pos, neg):
    a = re.findall(r"[a-z]+", pos.lower())
    b = re.findall(r"[a-z]+", neg.lower())
    if len(a) != len(b):
        return None
    diff = [i for i,(x,y) in enumerate(zip(a,b)) if x != y]
    if len(diff) != 2:
        return None
    i,j = diff
    avoid = {"and","or","with","in","of","on","is","one","two","colored","colour","color","looking"}
    if (j+1 >= len(a) or a[i] not in COLORS or a[j] not in COLORS or
            a[i] != b[j] or a[j] != b[i] or a[i+1] == a[j+1] or
            {a[i+1],a[j+1]} & (set(COLORS) | avoid)):
        return None
    return [[a[i+1], a[i]], [a[j+1], a[j]]]


def prepare_external():
    EXT.mkdir(exist_ok=True)
    all_gqa = [item for s in ("train","val","test") for item in read(ROOT / f"{s}.json")]
    known = [signature(item["image"]) for item in all_gqa]
    pixel_hashes = {p for p,_ in known}
    report = defaultdict(Counter)
    annotations = read(ROOT / "controlled_images_dataset.json")
    paths = {Path(r["image_path"]).name for r in annotations}
    with open_tar(ROOT / "controlled_a.tar.gz") as archive:
        dest = EXT / "whatsup_images"
        dest.mkdir(exist_ok=True)
        for member in archive:
            name = Path(member.name).name
            if member.isfile() and name in paths:
                with archive.extractfile(member) as handle:
                    (dest / name).write_bytes(handle.read())

    def clean(name, path):
        if not path.exists():
            report[name]["missing_image"] += 1
            return None
        pix, dhash = signature(path)
        if pix in pixel_hashes or any((dhash ^ other).bit_count() <= 4 for _, other in known):
            report[name]["gqa_overlap_or_near_duplicate"] += 1
            return None
        report[name]["retained"] += 1
        return digest(path)

    whats = []
    for row in annotations:
        path = dest / Path(row["image_path"]).name
        identity = clean("whatsup", path)
        if identity:
            whats.append(dict(id=path.stem, image=str(path), image_sha256=identity,
                              captions=row["caption_options"],
                              queries=[parse_spatial(t) for t in row["caption_options"]]))
    sugar = []
    for row in read(CACHED_SUGAR / "swap_att.json"):
        path = CACHED_SUGAR / "images" / row["filename"]
        identity = clean("sugarcrepe_pp", path)
        if identity:
            captions = [row["caption"], row["negative_caption"], row["caption2"]]
            color = parse_colors(*captions[:2])
            if color:
                report["sugarcrepe_pp"]["parsed_color_only"] += 1
            sugar.append(dict(id=row["id"], image=str(path), image_sha256=identity, captions=captions, color=color))
    write(EXT / "whatsup.json", whats)
    write(EXT / "sugarcrepe_pp.json", sugar)
    write(EXT / "audit.json", {k: dict(v) for k,v in report.items()})


def proposals():
    boxes = []
    for n in (2, 3):
        boxes.extend([x/n,y/n,(x+1)/n,(y+1)/n] for y in range(n) for x in range(n))
    for side in (.34, .58):
        for y in (.25, .5, .75):
            for x in (.25, .5, .75):
                boxes.append([max(0,x-side/2),max(0,y-side/2),min(1,x+side/2),min(1,y+side/2)])
    return torch.tensor(boxes, device=DEV)


def color_scores(entity, colors, label_ids, color_ids):
    cat_prob = entity.softmax(-1)
    color_prob = colors.softmax(-1)
    l,r = label_ids
    a,b = color_ids
    scores = []
    for i,j in ((a,b),(b,a)):
        left = cat_prob[:,l] * color_prob[:,i]
        right = cat_prob[:,r] * color_prob[:,j]
        scores.append((left.sum()*right.sum() - (left*right).sum()).clamp_min(1e-20).log().item())
    return scores


@torch.inference_mode()
def evaluate_external():
    verify_frozen()
    model = Binder(hidden=read("config.json")["hidden"]).to(DEV).eval()
    model.load_state_dict(torch_load(RUN / "frozen.pt"))
    enc = load_encoder()
    cached = torch_load(ROOT / "vocabulary.pt")
    types, masks, color_prototypes = (cached[k].to(DEV) for k in ("types","masks","colors"))
    train_ontology = read(ROOT / "ontology.json")
    whats = read(EXT / "whatsup.json")
    sugar = read(EXT / "sugarcrepe_pp.json")
    requested = {x for r in whats for l,_,b in r["queries"] for x in (l,b)}
    requested |= {x for r in sugar if r["color"] for x,_ in r["color"]}
    extra = sorted(requested - set(train_ontology))
    _, _, extra_vectors = text_features(enc, extra)
    cat = torch.cat((cached["categories"], extra_vectors)).to(DEV)
    label_ids = {label:i for i,label in enumerate(train_ontology+extra)}
    templates = sorted({caption.lower() for row in whats+sugar for caption in row["captions"]})
    _, _, native_text = text_features(enc, templates)
    native_text = torch.nn.functional.normalize(native_text,dim=-1)
    native_lookup = {t:i for i,t in enumerate(templates)}
    slope, bias = enc.model.logit_scale.float().exp().cpu().item(), enc.model.logit_bias.float().cpu().item()
    grid = proposals()
    options = (("B",1,False),("C1",1,True),("C2",2,True),("C4",4,True),("C8",8,True))
    if any(digest(row["image"]) != row["image_sha256"] for row in whats+sugar):
        raise RuntimeError("External image bytes differ from frozen manifests")
    metrics = {}
    for key,rows in (("whatsup",whats),("sugarcrepe_pp",sugar)):
        result = []
        for offset in range(0,len(rows),24):
            batch = rows[offset:offset+24]
            patch_tokens, pools = image_features(enc,batch)
            pools = torch.nn.functional.normalize(pools,dim=-1)
            vectors = []
            for i,row in enumerate(batch):
                texts = native_text[[native_lookup[t.lower()] for t in row["captions"]]]
                scores = (slope * (texts @ pools[i]) + bias).tolist()
                vectors.append({**row,"A":scores})
            if key == "whatsup":
                queries = [q for row in batch for q in row["queries"]]
                pred = torch.tensor([PREDICATES.index(p) for _,p,_ in queries],device=DEV)
                patches = patch_tokens.repeat_interleave(4,dim=0).to(DEV)
                boxes = grid[None].expand(len(queries),-1,-1)
                valid = torch.ones(boxes.shape[:2],device=DEV,dtype=torch.bool)
                # Pointer vocabulary reserves 32 slots for proposal boxes.
                boxes = torch.nn.functional.pad(boxes, (0,0,0,32-boxes.shape[1]))
                valid = torch.nn.functional.pad(valid, (0,32-valid.shape[1]))
                for tag,rounds,revise in options:
                    with autocast():
                        ent, role, _ = model(patches,boxes,valid,types[pred,None],masks[pred,None],cat,
                                             color_prototypes,rounds,revise)
                    for i,record in enumerate(vectors):
                        scores = []
                        for j,(left,_,right) in enumerate(record["queries"]):
                            k = i*4+j
                            scores.append(score_caption(ent[k:k+1],role[k:k+1],
                                          [(label_ids[left],label_ids[right])]).item())
                        record[tag] = scores
            else:
                # Adjectival color swaps only. This readout uses entity-local color and class scores.
                pred = PREDICATES.index("near")
                ids = [i for i,r in enumerate(batch) if r["color"]]
                if ids:
                    boxes = torch.nn.functional.pad(grid,(0,0,0,32-len(grid)))[None].expand(len(ids),-1,-1)
                    valid = (torch.arange(32,device=DEV)[None] < len(grid)).expand(len(ids),-1)
                    with autocast():
                        ent, _, color = model(patch_tokens[ids].to(DEV),boxes,valid,
                                              types[pred][None,None].expand(len(ids),-1,-1,-1),
                                              masks[pred][None,None].expand(len(ids),-1,-1),cat,
                                              color_prototypes,1,False)
                    for j,i in enumerate(ids):
                        slots = batch[i]["color"]
                        vectors[i]["B_C_entity_only"] = color_scores(ent[j,:len(grid)],color[j,:len(grid)],
                            [label_ids[l] for l,_ in slots], [COLORS.index(c) for _,c in slots])
            result.extend(vectors)
        write(RUN / f"{key}_predictions.json", result)
        if key == "whatsup":
            groups = defaultdict(dict)
            for r in result:
                l,p,b = r["queries"][0]
                groups[l,b][p] = r
            paired = []
            for group in groups.values():
                for p,q in (("left of","right of"),("on","under")):
                    if p in group and q in group:
                        a,b = group[p],group[q]
                        i = [v[1] for v in a["queries"]].index(q)
                        j = [v[1] for v in b["queries"]].index(p)
                        paired.append(dict(ids=[a["id"],b["id"]], **{tag:[[a[tag][0],a[tag][i]],[b[tag][j],b[tag][0]]]
                                           for tag in ["A", *[v[0] for v in options]]}))
            write(RUN / "whatsup_2x2_predictions.json", paired)
            metrics[key] = {tag: dict(image=ratio(r[tag][0]>max(r[tag][1:]) for r in result),
                                     strict_2x2=ratio(strict_pair(r[tag]) for r in paired),
                                     four_image_set=ratio(all(r[tag][0]>max(r[tag][1:]) for r in g.values())
                                                          for g in groups.values() if len(g)==4))
                            for tag in ["A", *[v[0] for v in options]]}
        else:
            subset = [r for r in result if "B_C_entity_only" in r]
            metrics[key] = dict(A_original=ratio(r["A"][0]>r["A"][1] for r in result),
                                A_both=ratio(min(r["A"][0],r["A"][2])>r["A"][1] for r in result),
                                A_color_subset=ratio(r["A"][0]>r["A"][1] for r in subset),
                                B_C_color_subset=ratio(r["B_C_entity_only"][0]>r["B_C_entity_only"][1] for r in subset))
    assert metrics["whatsup"]["B"] == metrics["whatsup"]["C1"]
    write(RUN / "external_metrics.json", metrics)
    write(RUN / "external_gpu.json", hardware())


if __name__ == "__main__":
    if sys.argv[1] == "prepare":
        prepare_external()
    else:
        evaluate_external()
