"""Build score-independent views and alternative captions from frozen training boxes."""
import hashlib
import re
from pathlib import Path
from PIL import Image, ImageOps

PAST={"wearing":"worn","holding":"held","playing":"played","riding":"ridden","carrying":"carried",
      "catching":"caught","throwing":"thrown","pushing":"pushed","pulling":"pulled","kicking":"kicked",
      "painting":"painted","washing":"washed","walking":"walked","dragging":"dragged","swinging":"swung"}
RX=re.compile(r"^the ([^.]{1,65}?) is to the (left|right) of the ([^.]{1,65}?)\.?$",re.I)
def inverse(text):
    return re.sub(r"\b(left|right)\b",lambda m: "right" if m[0]=="left" else "left",text)

def views(rows,root):
    folder=root/"views";folder.mkdir(exist_ok=True)
    for idx,r in enumerate(rows):
        rel=r["verb"];a,b=r["pos"][4:-1].split(" "+rel+" the ")
        r["nountexts"]=["a photo of the "+a+".","a photo of the "+b+"."]
        def paraphrase(a,b):
            if r["kind"]=="space":return "The "+b+" "+inverse(rel)+" the "+a+"."
            return "The "+b+" is being "+PAST[rel.split()[-1]]+" by the "+a+"."
        r["rpos"],r["rneg"]=paraphrase(a,b),paraphrase(b,a)
        with Image.open(r["path"]) as opened:im=opened.convert("RGB")
        crops=[]
        for j,(x,y,X,Y) in enumerate(r["boxes"]):
            dx=(X-x)*.08;dy=(Y-y)*.08
            crop=im.crop((max(0,int(x-1-dx)),max(0,int(y-1-dy)),min(im.width,int(X+dx+1)),min(im.height,int(Y+dy+1))))
            crops.append(crop)
        r["crops"]=[]
        for j,crop in enumerate(crops):
            path=folder/f"c{idx}-{j}.png";crop.save(path);r["crops"].append(str(path))
        if r["kind"]!="space":continue
        flip=folder/f"f{idx}.png";ImageOps.mirror(im).save(flip);r["flip"]=str(flip)
        bits=int(hashlib.sha256(r["id"].encode()).hexdigest()[:12],16)
        fixed=bits%2;x0=88+(bits//2)%85;y0=70+(bits//251)%90
        target=ImageOps.contain(crops[fixed],(58,66));anchor=ImageOps.contain(crops[1-fixed],(59,65))
        r["composite"]=[]
        for j in (0,1):
            canvas=Image.new("RGB",(264,244),tuple(180+((bits>>(k*6))%49) for k in range(3)))
            # Make the original positive true in the first rendering and false in the second.
            subject_left=("left" in rel) != bool(j)
            anchor_right=subject_left if fixed==0 else not subject_left
            x1=x0+(70 if anchor_right else -70)
            for obj,x,y in [(target,x0,y0),(anchor,x1,y0+8)]:
                canvas.paste(obj,(x-obj.width//2,y-obj.height//2))
            name=folder/f"p{idx}-{j}.png";canvas.save(name);r["composite"].append(str(name))
    return rows
