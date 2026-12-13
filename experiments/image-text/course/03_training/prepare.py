from PIL import Image, ImageDraw, ImageOps
from data import ROOT, assemble, hashfile, read, store
import random

d=assemble()
store(ROOT/"dataset.json",d)
meta={"dataset_sha256":hashfile(ROOT/"dataset.json"),"protocol_sha256":hashfile(ROOT/"protocol.txt"),
      "pool_sha256":hashfile(ROOT/"pool.gz"),"source":read(ROOT/"source.json"),
      "counts":{k:len(v) for k,v in d.items() if isinstance(v,list)}}
store(ROOT/"data-freeze.json",meta)
rng=random.Random(827);rows=[]
for kind in ("action","space"):
    rows+=rng.sample([r for r in d["train"] if r["kind"]==kind],8)
board=Image.new("RGB",(1080,4*247),"#f8f7f1");draw=ImageDraw.Draw(board)
for i,r in enumerate(rows):
    col=i%4;top=(i//4)*247;left=col*270
    with Image.open(r["path"]) as im:
        pic=ImageOps.contain(im.convert("RGB"),(264,195));board.paste(pic,(left,top))
    import textwrap
    draw.multiline_text((left,top+197),"\n".join(textwrap.wrap(r["pos"],40)),fill="black")
board.save(ROOT/"training-spot.jpg",quality=89)
print("PREPARED",meta["counts"],flush=True)
