"""G0/G1/G2/G3 driver. Test feature extraction requires a frozen run."""
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
import random
import sys
import time

import torch
from torch.nn import functional as F
from PIL import Image

from binder import Binder
from prepare import ACTION, SPATIAL, HELD

ROOT = Path("data")
RUN = Path(os.environ.get("GPU_V1_RUN", "run"))
REVISION = "7fd15f0689c79d79e38b1c2e2e2370a7bf2761ed"
PREDICATES = sorted(ACTION | SPATIAL)
COLORS = ("black", "blue", "brown", "gray", "green", "orange", "pink", "purple", "red", "white", "yellow")
DEV = "cuda:0"
IGNORE = -100


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def digest(path):
    with open(path, "rb") as stream:
        return sha256(stream.read()).hexdigest()


def torch_load(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def autocast():
    return torch.autocast("cuda", dtype=torch.bfloat16)


def hardware():
    return dict(name=torch.cuda.get_device_name(0), visible=os.environ["CUDA_VISIBLE_DEVICES"],
                torch=torch.__version__, cuda=torch.version.cuda, bf16=torch.cuda.is_bf16_supported(),
                peak_allocated=torch.cuda.max_memory_allocated(), peak_reserved=torch.cuda.max_memory_reserved())


def load_encoder():
    sys.path.insert(0, str(Path(__file__).parent / "reference"))
    from siglip_model import SiglipEncoder
    enc = SiglipEncoder(REVISION, precision="bfloat16")
    enc.model.requires_grad_(False)
    return enc


@torch.inference_mode()
def text_features(enc, labels):
    tokens, masks, pooled = [], [], []
    for start in range(0, len(labels), 128):
        batch = enc.processor(text=labels[start:start+128], padding="max_length", max_length=64,
                              truncation=True, return_attention_mask=True, return_tensors="pt")
        # Native SigLIP scores pad-to-64 without masking. The learned reader uses the
        # tokenizer mask only for aggregating lexical tokens into structure nodes.
        result = enc.model.text_model(input_ids=batch["input_ids"].to(DEV), return_dict=True)
        tokens.append(result.last_hidden_state.cpu())
        masks.append(batch["attention_mask"].cpu())
        pooled.append(result.pooler_output.float().cpu())
    return torch.cat(tokens), torch.cat(masks), torch.cat(pooled)


@torch.inference_mode()
def image_features(enc, items):
    patches, pooled = [], []
    for start in range(0, len(items), 32):
        images = []
        for item in items[start:start+32]:
            with Image.open(item["image"]) as im:
                images.append(im.convert("RGB"))
        pixels = enc.processor(images=images, return_tensors="pt")["pixel_values"].to(DEV, enc.dtype)
        result = enc.model.vision_model(pixel_values=pixels, return_dict=True)
        patches.append(result.last_hidden_state.cpu())
        pooled.append(result.pooler_output.float().cpu())
    return torch.cat(patches), torch.cat(pooled)


def verify_frozen():
    lock = read(RUN / "freeze.json")
    for target, sha in lock["files"].items():
        if digest(target) != sha:
            raise RuntimeError(f"Frozen input changed: {target}")


def encode(split):
    if split == "test":
        verify_frozen()
    enc = load_encoder()
    start = time.time()
    labels = read(ROOT / "ontology.json")
    feature_path = ROOT / "vocabulary.pt"
    if not feature_path.exists():
        types, masks, _ = text_features(enc, PREDICATES)
        _, _, categories = text_features(enc, labels)
        _, _, colors = text_features(enc, list(COLORS))
        torch.save(dict(types=types, masks=masks, categories=categories, colors=colors), feature_path)
    items = read(ROOT / f"{split}.json")
    if any(digest(item["image"]) != item["image_sha256"] for item in items):
        raise RuntimeError(f"{split} image bytes differ from the manifest")
    patches, pooled = image_features(enc, items)
    assert patches.shape == (len(items), 196, 768)
    assert pooled.shape == (len(items), 768) and torch.isfinite(patches).all()
    torch.save(dict(patches=patches, pooled=pooled, ids=[item["id"] for item in items]),
               ROOT / f"{split}_features.pt")
    write(RUN / f"encode_{split}.json", {**hardware(), "seconds": time.time()-start,
          "revision": REVISION, "frozen_parameter_count": sum(p.numel() for p in enc.model.parameters()),
          "patch_shape": list(patches.shape), "text_shape": list(torch_load(feature_path)["types"].shape)})


@torch.inference_mode()
def smoke_interface():
    enc = load_encoder()
    item = {"image": "data/interface.jpg"}
    patches, pool = image_features(enc, [item])
    tokens, mask, text = text_features(enc, ["holding", "a person holding a cup"])
    expected = enc.model.vision_model.head(patches.to(DEV)).float().cpu()
    with Image.open(item["image"]) as im:
        v, t, _ = enc.features([im.convert("RGB")], ["holding", "a person holding a cup"])
    assert torch.allclose(F.normalize(text, dim=-1), t.cpu(), atol=1e-6)
    assert torch.allclose(F.normalize(pool, dim=-1), v.cpu(), atol=1e-6)
    assert torch.allclose(pool, expected, atol=1e-6)
    boxes = torch.tensor([[[0., 0., .45, .5], [.55, .5, 1., 1.], [0., .5, .5, 1.]]], device=DEV)
    model = Binder().to(DEV)
    with autocast():
        args = (patches.to(DEV), boxes, torch.ones((1, 3), device=DEV, dtype=torch.bool),
                tokens[None].to(DEV), mask[None].to(DEV), text.to(DEV), text.to(DEV))
        classes, static, _ = model(*args, 1, False)
        _, first, _ = model(*args, 1, True)
        _, fourth, _ = model(*args, 4, True)
    assert torch.equal(static, first)
    assert not torch.equal(first, fourth) and torch.isfinite(classes).all()
    assert fourth.softmax(-1)[0, 0, 2, 4] > 0
    assert fourth.softmax(-1)[0, 0, 2, 3] == 0
    write(RUN / "G0.json", {**hardware(), "patch_shape": list(patches.shape),
          "text_shape": list(tokens.shape), "baseline_matches_existing_encoder": True,
          "B_matches_C_round1": True, "revision_changes_distribution": True})


class Corpus:
    def __init__(self, split):
        self.rows = read(ROOT / f"{split}.json")
        features = torch_load(ROOT / f"{split}_features.pt")
        assert [row["id"] for row in self.rows] == features["ids"]
        self.patches = features["patches"]
        self.pooled = features["pooled"]
        self.vocab = read(ROOT / "ontology.json")
        self.names = {label: i for i, label in enumerate(self.vocab)}
        vocabulary = torch_load(ROOT / "vocabulary.pt")
        self.categories = vocabulary["categories"].to(DEV)
        self.types = vocabulary["types"].to(DEV)
        self.masks = vocabulary["masks"].to(DEV)
        self.colors = vocabulary["colors"].to(DEV)

    def batch(self, specs):
        shape = len(specs), 32
        structures = len(specs[0][1])
        box = torch.zeros((*shape, 4))
        valid = torch.zeros(shape, dtype=torch.bool)
        names = torch.full(shape, IGNORE, dtype=torch.long)
        colors = torch.full(shape, IGNORE, dtype=torch.long)
        pred = torch.empty((len(specs), structures), dtype=torch.long)
        targets = torch.full((len(specs), structures, 3), IGNORE, dtype=torch.long)
        for i, (idx, edges, link) in enumerate(specs):
            row = self.rows[idx]
            count = len(row["names"])
            box[i, :count] = torch.tensor(row["boxes"])
            valid[i, :count] = True
            names[i, :count] = torch.tensor([self.names[n] for n in row["names"]])
            for j, labels in enumerate(row["attributes"]):
                known = set(labels) & set(COLORS)
                if len(known) == 1:
                    colors[i, j] = COLORS.index(known.pop())
            for slot, (a, p, b) in enumerate(edges):
                pred[i, slot] = PREDICATES.index(p)
                targets[i, slot, :2] = torch.tensor((a, b))
            if link is not None:
                source, target = link
                targets[i, source, 2] = 32 + target
                targets[i, target, 2] = edges[target][2]
        patches = self.patches[torch.tensor([idx for idx, _, _ in specs])].to(DEV)
        pred = pred.to(DEV)
        return (patches, box.to(DEV), valid.to(DEV), self.types[pred], self.masks[pred], self.categories, self.colors), names.to(DEV), targets.to(DEV), colors.to(DEV)


def make_spec(row, index, chain, rng):
    edges = row["edges"]
    if not chain:
        return index, [rng.choice(edges)], None
    distractors = [e for e in row["all_edges"] if e not in edges and e[0] != edges[1][0] and e[1] not in {x[1] for x in edges}]
    if not distractors:
        distractors = [e for e in row["all_edges"] if e not in edges]
    distractor = rng.choice(distractors) if distractors else (IGNORE, "next to", IGNORE)
    order = rng.sample(range(3), 3)
    with_distractor = [*edges, distractor]
    return index, [with_distractor[i] for i in order], (order.index(0), order.index(1))


def score_caption(entity, roles, names):
    # Marginalize soft role pointers over entities matching the text's two class names.
    probabilities = entity.softmax(-1)
    p = roles[:, 0, :2, :32].softmax(-1)
    scores = []
    for left, right in names:
        lhs = p[:, 0] * probabilities[..., left]
        rhs = p[:, 1] * probabilities[..., right]
        scores.append(((lhs.sum(-1) * rhs.sum(-1) - (lhs * rhs).sum(-1)).clamp_min(1e-20)).log())
    return torch.stack(scores, dim=-1)


def loss_for(entity, roles, attributes, names, targets, colors, specs, corpus):
    binding = F.cross_entropy(roles.flatten(0, 2), targets.flatten(), ignore_index=IGNORE)
    category = F.cross_entropy(entity.flatten(0, 1), names.flatten(), ignore_index=IGNORE)
    color_loss = F.cross_entropy(attributes.flatten(0,1), colors.flatten(), ignore_index=IGNORE, reduction="sum")
    color_loss = color_loss / (colors != IGNORE).sum().clamp_min(1)
    ranking = []
    for i, (idx, edges, link) in enumerate(specs):
        row = corpus.rows[idx]
        if link is not None or not row["reverse_caption"] or edges[0] != row["edges"][0]:
            continue
        a, _, b = edges[0]
        left, right = corpus.names[row["names"][a]], corpus.names[row["names"][b]]
        ranking.append((i, left, right))
    if ranking:
        idx, left, right = [torch.tensor(x, device=DEV) for x in zip(*ranking)]
        prob = entity[idx].softmax(-1)
        left = prob.gather(-1, left[:, None, None].expand(-1, 32, 1)).squeeze(-1)
        right = prob.gather(-1, right[:, None, None].expand(-1, 32, 1)).squeeze(-1)
        p0, p1 = roles[idx, 0, :2, :32].softmax(-1).unbind(1)
        collision = (p0*p1*left*right).sum(-1)
        pos = ((p0*left).sum(-1)*(p1*right).sum(-1)-collision).clamp_min(1e-20).log()
        neg = ((p0*right).sum(-1)*(p1*left).sum(-1)-collision).clamp_min(1e-20).log()
        ranking_loss = F.softplus(neg-pos).mean()
    else:
        ranking_loss = 0.
    return binding + .55 * category + .20 * color_loss + .35 * ranking_loss, binding, category, color_loss


@torch.inference_mode()
def predict(model, corpus, rounds, revise):
    predictions = []
    for chain in (False, True):
        specs = [make_spec(row, idx, chain, random.Random(733 + idx)) if chain
                 else (idx, [row["edges"][0]], None)
                 for idx, row in enumerate(corpus.rows) if (len(row["edges"]) == 2) == chain]
        for start in range(0, len(specs), 16):
            batch = specs[start:start+16]
            args, names, targets, colors = corpus.batch(batch)
            with autocast():
                entity, roles, attributes = model(*args, rounds, revise)
            ent = entity.argmax(-1).cpu()
            picked = roles.argmax(-1).cpu()
            probs = roles.softmax(-1).cpu()
            for j, (idx, edges, link) in enumerate(batch):
                row = corpus.rows[idx]
                direct_slots = link if chain else (0,)
                actual = [[edges[slot][0], edges[slot][2]] for slot in direct_slots]
                guessed = [picked[j, slot, :2].tolist() for slot in direct_slots]
                category_ok = [ent[j, obj].item() == corpus.names[row["names"][obj]] for a, b in actual for obj in (a,b)]
                exact = guessed == actual
                link_ok = None if link is None else picked[j, link[0], 2].item() == 32 + link[1]
                a, _, b = row["edges"][0]
                swapped = None
                if row["reverse_caption"]:
                    l, r = (corpus.names[row["names"][x]] for x in (a,b))
                    slot = direct_slots[0]
                    swapped = score_caption(entity[j:j+1], roles[j:j+1, slot:slot+1], [(l,r), (r,l)])[0].tolist()
                predictions.append(dict(id=row["id"], selected_edges=row["edges"], slot_order=edges, link=link,
                                        gold=actual, prediction=guessed, category_ok=category_ok,
                                        color_gold=colors[j, :len(row["names"])].tolist(),
                                        color_prediction=attributes[j, :len(row["names"])].argmax(-1).cpu().tolist(),
                                        entity_prediction=[corpus.vocab[x] for x in ent[j, :len(row["names"])].tolist()],
                                        role_probability=probs[j, list(direct_slots), :2, :len(row["names"])].tolist(),
                                        link_probability=None if link is None else probs[j, link[0], 2].tolist(),
                                        roles_exact=exact, link_exact=link_ok,
                                        chain_exact=exact and link_ok if chain else None,
                                        held_pair=row["held_pair"], held_enrichment=row.get("held_enrichment",False),
                                        same_class=row["same_class_distractor"],
                                        reverse_scores=swapped, action=row["edges"][0][1] in ACTION))
    return predictions


def ratio(values):
    values = list(values)
    return dict(correct=sum(values), total=len(values), accuracy=sum(values)/len(values) if values else None)


def summary(records):
    return dict(color=ratio(a == b for r in records for a,b in zip(r["color_gold"],r["color_prediction"]) if a != IGNORE),
                entity=ratio(x for r in records for x in r["category_ok"]),
                binding_roles=ratio(x == y for r in records for gold, pred in zip(r["gold"], r["prediction"]) for x,y in zip(gold,pred)),
                binding_strict=ratio(r["roles_exact"] for r in records),
                entity_correct_structure_wrong=sum(all(r["category_ok"]) and not r["roles_exact"] for r in records),
                complex=ratio(r["chain_exact"] for r in records if r["chain_exact"] is not None),
                link=ratio(r["link_exact"] for r in records if r["link_exact"] is not None),
                held_combination=ratio(r["chain_exact"] for r in records if r["held_pair"]),
                same_class=ratio(r["roles_exact"] for r in records if r["same_class"]),
                action=ratio(r["roles_exact"] for r in records if r["action"]),
                spatial=ratio(r["roles_exact"] for r in records if not r["action"]),
                role_swap=ratio(r["reverse_scores"][0] > r["reverse_scores"][1] for r in records if r["reverse_scores"] is not None))


def train(smoke):
    config = read("config.json")
    rng = random.Random(config["seed"])
    torch.manual_seed(config["seed"])
    torch.set_float32_matmul_precision("high")
    train_corpus = Corpus("train")
    val = Corpus("val")
    model = Binder(hidden=config["hidden"]).to(DEV)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["lr"])
    chains = [i for i, row in enumerate(train_corpus.rows) if len(row["edges"]) == 2]
    tag = "smoke" if smoke else "formal"
    g1 = config["smoke_steps"] if smoke else config["g1_steps"]
    g2 = 0 if smoke else config["g2_steps"]
    best = -1.
    start = time.time()
    with (RUN / f"{tag}_curve.jsonl").open("x", encoding="utf-8") as curve:
        for step in range(1, g1+g2+1):
            model.train()
            revise = step > g1
            chain = revise and step % 3 == 0 and bool(chains)
            indices = chains if chain else range(len(train_corpus.rows))
            batch = [make_spec(train_corpus.rows[i], i, chain, rng)
                     for i in rng.sample(indices, min(config["batch_size"], len(indices)))]
            args, names, targets, colors = train_corpus.batch(batch)
            depth = rng.randint(1, 4) if revise else 1
            optimizer.zero_grad(set_to_none=True)
            with autocast():
                entity, roles, attributes = model(*args, depth, revise)
                loss, binding, category, color_loss = loss_for(entity, roles, attributes, names, targets, colors, batch, train_corpus)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Nonfinite loss at step {step}")
            loss.backward()
            grad = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            if step == 1 or step % 10 == 0:
                record = dict(step=step, stage="G2" if revise else "G1", rounds=depth, loss=loss.item(),
                              role_loss=binding.item(), entity_loss=category.item(), color_loss=color_loss.item(), grad=grad.item())
                curve.write(json.dumps(record) + "\n")
                curve.flush()
            if step == g1:
                torch.save(model.state_dict(), RUN / f"{tag}_G1.pt")
            if step == g1 or (revise and ((step-g1) % config["validation_every"] == 0 or step == g1+g2)):
                model.eval()
                stats = summary(predict(model, val, 4 if revise else 1, revise))
                print(tag, step, json.dumps(stats), flush=True)
                curve.write(json.dumps(dict(step=step, validation=stats)) + "\n")
                curve.flush()
                if revise:
                    torch.save(model.state_dict(), RUN / f"G2_step{step}.pt")
                    value = stats["binding_strict"]["accuracy"] + (stats["complex"]["accuracy"] or 0)
                    if value > best:
                        best = value
                        torch.save(model.state_dict(), RUN / "frozen.pt")
                        write(RUN / "selection.json", dict(step=step, criterion=value, validation=stats))
    write(RUN / f"{tag}_training.json", {**hardware(), "steps": g1+g2, "seconds": time.time()-start,
                                       "chains_available": len(chains), "validation_only_selection": True})


def freeze():
    manifests = {split: read(ROOT / f"{split}.json") for split in ("train", "val", "test")}
    seen_ids, seen_pixels = set(), set()
    for rows in manifests.values():
        ids, pixels = {r["id"] for r in rows}, {r["pixel_sha256"] for r in rows}
        assert len(ids) == len(rows) == len(pixels)
        assert not seen_ids & ids and not seen_pixels & pixels
        seen_ids |= ids
        seen_pixels |= pixels
    assert all(not r["held_pair"] for s in ("train","val") for r in manifests[s])
    assert any(r["held_pair"] for r in manifests["test"])
    files = [RUN / "frozen.pt", RUN / "selection.json", Path("config.json"), Path("binder.py"),
             Path("gpu_v1.py"), Path("prepare.py"), Path("held_supplement.py"), Path("reference/siglip_model.py"),
             ROOT / "ontology.json", ROOT / "vocabulary.pt"]
    files += [ROOT / f"{split}.json" for split in manifests]
    if (ROOT / "external").exists():
        files += [Path("external_eval.py"), *sorted((ROOT / "external").glob("*.json"))]
    write(RUN / "freeze.json", dict(files={str(p): digest(p) for p in files}, revision=REVISION,
          comparison=["A", "B", "C1", "C2", "C4", "C8"], Oracle_assisted=True,
          samples={k: len(v) for k,v in manifests.items()}))


def caption(labels, pred):
    return f"the {labels[0]} is {pred} the {labels[1]}"


def strict_pair(matrix):
    a,b = matrix
    return a[0] > a[1] and b[1] > b[0] and a[0] > b[0] and b[1] > a[1]


def make_pairs(corpus):
    # Match two real images with the same directed class names and contradictory predicates.
    # This avoids rewarding simple noun changes. Never reuse an image in this stratum.
    cols = ("left of", "right of"), ("above", "below"), ("on", "under"), ("behind", "in front of")
    candidate = {}
    for i, row in enumerate(corpus.rows):
        if row.get("held_enrichment"):
            continue
        a, p, b = row["edges"][0]
        left, right = row["names"][a], row["names"][b]
        if left == right:
            continue
        candidate.setdefault((left, p, right), []).append(i)
    pairs, used = [], set()
    for key, indices in sorted(candidate.items()):
        l,p,r = key
        for first, second in cols:
            if p != first:
                continue
            for i,j in zip(indices, candidate.get((l,second,r), [])):
                if {i,j} & used:
                    continue
                # Reject if another instance annotation makes the cross-caption explicitly true.
                cross = ((i,second), (j,first))
                if any(any(q == other and corpus.rows[k]["names"][a] == l and corpus.rows[k]["names"][b] == r
                           for a,q,b in corpus.rows[k]["all_edges"]) for k,other in cross):
                    continue
                pairs.append((i,j,(l,first,r),(l,second,r),"contradictory_same_names"))
                used.update((i,j))
    # A distinct diagnostic stratum with mismatched entity names and annotated image pairs.
    # No same-name contrast is inferred from these easier four-cell cases.
    eligible = [i for i,r in enumerate(corpus.rows) if i not in used and r["reverse_caption"] and not r.get("held_enrichment")]
    remaining = set(eligible)
    for i in eligible:
        if i not in remaining:
            continue
        row = corpus.rows[i]
        a,p,b = row["edges"][0]
        left,right = row["names"][a],row["names"][b]
        for j in sorted(remaining-{i}):
            other = corpus.rows[j]
            x,q,y = other["edges"][0]
            l2,r2 = other["names"][x],other["names"][y]
            if p != q or (left in other["names"] and right in other["names"]) or (l2 in row["names"] and r2 in row["names"]):
                continue
            pairs.append((i,j,(left,p,right),(l2,q,r2),"entity_mismatch"))
            remaining.difference_update((i,j))
            break
    return pairs


@torch.inference_mode()
def evaluate():
    verify_frozen()
    corpus = Corpus("test")
    model = Binder(hidden=read("config.json")["hidden"]).to(DEV)
    model.load_state_dict(torch_load(RUN / "frozen.pt"))
    model.eval()
    enc = load_encoder()
    pairs = make_pairs(corpus)
    texts = set()
    swapped_rows = []
    for i,row in enumerate(corpus.rows):
        if row["reverse_caption"] and not row.get("held_enrichment"):
            a,p,b = row["edges"][0]
            names = row["names"]
            options = [caption((names[a],names[b]),p),caption((names[b],names[a]),p)]
            texts.update(options)
            swapped_rows.append((i, options))
    for _,_,first,second,_ in pairs:
        texts.update(caption((left,right),p) for left,p,right in (first,second))
    options = sorted(texts)
    _, _, pooled = text_features(enc, options)
    pooled = {t: v for t,v in zip(options, F.normalize(pooled, dim=-1))}
    visual_pool = F.normalize(corpus.pooled, dim=-1)
    slope, bias = enc.model.logit_scale.float().exp().cpu().item(), enc.model.logit_bias.float().cpu().item()
    del enc

    def native(i, sentences):
        return [(slope * (visual_pool[i] @ pooled[t]).item() + bias) for t in sentences]

    a_scores = [dict(id=corpus.rows[i]["id"], scores=native(i,text), captions=text) for i,text in swapped_rows]
    write(RUN / "A_predictions.json", a_scores)
    metrics = {"A": dict(role_swap=ratio(r["scores"][0] > r["scores"][1] for r in a_scores))}
    pair_rows = []
    for i,j,first,second,group in pairs:
        sentences = [caption((left,right),p) for left,p,right in (first,second)]
        pair_rows.append(dict(ids=[corpus.rows[i]["id"],corpus.rows[j]["id"]], captions=sentences,
                              group=group, A=[native(i,sentences),native(j,sentences)]))
    static = {}
    for tag, rounds, revise in (("B",1,False),("C1",1,True),("C2",2,True),("C4",4,True),("C8",8,True)):
        records = predict(model, corpus, rounds, revise)
        write(RUN / f"{tag}_predictions.json", records)
        primary = [r for r in records if not r["held_enrichment"]]
        metrics[tag] = summary(primary)
        metrics[tag]["held_combination_all"] = ratio(r["chain_exact"] for r in records if r["held_pair"])
        if tag == "B":
            static = {r["id"]: r for r in records}
        flips = Counter()
        for r in primary:
            before = static[r["id"]]["roles_exact"]
            after = r["roles_exact"]
            flips["corrected" if after else "regressed"] += int(before != after)
        metrics[tag]["binding_flips_vs_B"] = dict(flips)

        for result,(i,j,first,second,_) in zip(pair_rows,pairs):
            specs = [(image, [(IGNORE,p,IGNORE)], None) for image in (i,j) for _,p,_ in (first,second)]
            args,_,_,_ = corpus.batch(specs)
            with autocast():
                entity, roles, attributes = model(*args, rounds, revise)
            scores = []
            for k,(left,_,right) in enumerate((first,second,first,second)):
                scores.append(score_caption(entity[k:k+1], roles[k:k+1],
                              [(corpus.names[left],corpus.names[right])]).item())
            result[tag] = [scores[:2],scores[2:]]
    assert metrics["B"] == metrics["C1"]
    assert read(RUN / "B_predictions.json") == read(RUN / "C1_predictions.json")
    assert all(r["B"] == r["C1"] for r in pair_rows)
    for name,stats in metrics.items():
        stats["strict_2x2"] = {group: ratio(strict_pair(r[name]) for r in pair_rows if r["group"] == group)
                               for group in ("contradictory_same_names","entity_mismatch")}
    write(RUN / "paired_predictions.json", pair_rows)
    write(RUN / "metrics.json", metrics)
    b = {r["id"]: r for r in read(RUN / "B_predictions.json")}
    errors = []
    for r in read(RUN / "C4_predictions.json"):
        old = b[r["id"]]
        if all(r["category_ok"]) and not r["roles_exact"]:
            errors.append(dict(kind="entities_correct_roles_wrong", current=r, static=old["prediction"]))
        if old["roles_exact"] != r["roles_exact"]:
            errors.append(dict(kind="correction" if r["roles_exact"] else "regression",
                               current=r, static=old["prediction"]))
    write(RUN / "failure_cases.json", errors)
    write(RUN / "G3.json", {**hardware(), "B_equals_C1_summary": True, "same_checkpoint": digest(RUN / "frozen.pt")})


if __name__ == "__main__":
    if torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Isolate one BF16 GPU with CUDA_VISIBLE_DEVICES")
    RUN.mkdir(exist_ok=True)
    cmd = sys.argv[1]
    if cmd == "interface":
        smoke_interface()
    elif cmd == "encode":
        encode(sys.argv[2])
    elif cmd in ("smoke", "train"):
        train(cmd == "smoke")
    elif cmd == "freeze":
        freeze()
    elif cmd == "test":
        evaluate()
    else:
        raise ValueError(cmd)
