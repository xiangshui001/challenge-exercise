"""Encode candidate crops and native-head Patch ROI regions with frozen SigLIP."""
import json
import os
from pathlib import Path
import sys
import time

from PIL import Image
import torch
from torch.nn import functional as F

BASE = Path(os.environ.get("GPU_V1_RUN_ROOT", "/root/gpu-v1-20261209"))
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "gpu-v1-20261209" / "reference"))
from siglip_model import SiglipEncoder

DEVICE = "cuda:0"
REVISION = "7fd15f0689c79d79e38b1c2e2e2370a7bf2761ed"
DATA = Path("cache")


def load(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def manifest(split):
    return json.loads((BASE / "data" / f"{split}.json").read_bytes())


def crop_box(im, box):
    x1, y1, x2, y2 = box
    return im.crop((int(x1*im.width), int(y1*im.height),
                    max(int(x1*im.width)+1, round(x2*im.width)),
                    max(int(y1*im.height)+1, round(y2*im.height))))


def region_grid(boxes, n):
    t = (torch.arange(n, device=boxes.device, dtype=boxes.dtype) + .5) / n
    y, x = torch.meshgrid(t, t, indexing="ij")
    u = torch.stack((x,y), dim=-1)
    return (boxes[..., None, None, :2] + (boxes[..., None, None, 2:]-boxes[..., None,None,:2]) * u) * 2 - 1


@torch.inference_mode()
def main(split):
    if split == "test":
        from pilot import verify_freeze
        verify_freeze()
    DATA.mkdir(exist_ok=True)
    enc = SiglipEncoder(REVISION, precision="bfloat16")
    enc.model.requires_grad_(False)
    rows = manifest(split)
    previous = load(BASE/"data"/f"{split}_features.pt")
    assert previous["ids"] == [r["id"] for r in rows]
    boxes = torch.zeros(len(rows),32,4)
    for i,row in enumerate(rows):
        boxes[i,:len(row["boxes"])] = torch.tensor(row["boxes"])
    crop = torch.zeros(len(rows),32,768,dtype=torch.bfloat16)
    roi = torch.zeros_like(crop)
    start = time.time()
    for k in range(0,len(rows),16):
        images, keys = [], []
        for i,row in enumerate(rows[k:k+16],k):
            with Image.open(BASE/row["image"]) as im:
                rgb = im.convert("RGB")
                for j,box in enumerate(row["boxes"]):
                    images.append(crop_box(rgb,box))
                    keys.append((i,j))
        for off in range(0,len(images),96):
            pixels = enc.processor(images=images[off:off+96],return_tensors="pt")["pixel_values"].to(DEVICE,enc.dtype)
            result = enc.model.vision_model(pixel_values=pixels,return_dict=True).pooler_output.cpu()
            ii,jj = zip(*keys[off:off+96])
            crop[list(ii),list(jj)] = result
        patches = previous["patches"][k:k+16].to(DEVICE)
        b = len(patches)
        grid = region_grid(boxes[k:k+b].to(DEVICE),4).view(b,32*4,4,2)
        fmap = patches.float().view(b,14,14,768).permute(0,3,1,2)
        regs = F.grid_sample(fmap,grid,padding_mode="border",align_corners=False)
        tokens = regs.permute(0,2,3,1).reshape(b*32,16,768).to(enc.dtype)
        roi[k:k+b] = enc.model.vision_model.head(tokens).reshape(b,32,768).cpu()
        if k%64 == 0:
            print(split,k,len(rows),flush=True)
    assert torch.isfinite(crop).all() and torch.isfinite(roi).all()
    torch.save(dict(crop=crop,roi=roi,boxes=boxes,ids=previous["ids"]),DATA/f"{split}.pt")
    (DATA/f"{split}_encode.json").write_text(json.dumps(dict(
        images=len(rows),crops=sum(len(r["boxes"]) for r in rows),seconds=time.time()-start,
        allocated=torch.cuda.max_memory_allocated(),reserved=torch.cuda.max_memory_reserved(),
        gpu=torch.cuda.get_device_name(0),revision=REVISION),indent=2))


if __name__ == "__main__":
    main(sys.argv[1])
