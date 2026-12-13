"""Two inference-only SigLIP scorers for an explicit horizontal comparison."""
import argparse
import re
import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F
from transformers import AutoModel,AutoProcessor

PATTERN=re.compile(r"^the ([^.]{1,65}?) is to the (left|right) of the ([^.]{1,65}?)\.?$",re.I)
class SpatialVerifier:
    def __init__(self,checkpoint,device="cpu"):
        self.device=device
        self.processor=AutoProcessor.from_pretrained(checkpoint,use_fast=False,local_files_only=True)
        self.model=AutoModel.from_pretrained(checkpoint,local_files_only=True,torch_dtype=torch.float32,attn_implementation="sdpa").to(device).eval()
    def _features(self,kind,items):
        if kind=="text":
            inputs=self.processor(text=items,padding="max_length",max_length=64,truncation=True,return_tensors="pt").to(self.device)
            values=self.model.get_text_features(**inputs)
        else:
            inputs=self.processor(images=items,return_tensors="pt").to(self.device)
            values=self.model.get_image_features(**inputs)
        return F.normalize((values if isinstance(values,torch.Tensor) else values.pooler_output).float(),dim=-1)
    @torch.inference_mode()
    def score(self,image,caption,method="local"):
        match=PATTERN.fullmatch(caption.strip())
        image=image.convert("RGB")
        if not match:
            v=self._features("image",[image]);t=self._features("text",[caption])
            return float((self.model.logit_scale.exp()*(v@t.T)+self.model.logit_bias).item())
        a,side,b=match.groups()
        if method=="contrast":
            other="right" if side.lower()=="left" else "left"
            reverse=caption[:match.start(2)]+other+caption[match.end(2):]
            t=self._features("text",[caption,reverse]);v=self._features("image",[image])
            raw=self.model.logit_scale.exp()*(v@t.T)
            return float(((raw[0,0]-raw[0,1])*.5).item())
        if method!="local":raise ValueError(method)
        crops=[];xs=[]
        for w,h in ((.25,.45),(.45,.70),(.65,.90)):
            for x in np.linspace(w/2,1-w/2,5):
                for y in np.linspace(h/2,1-h/2,3):
                    crops.append(image.crop((round((x-w/2)*image.width),round((y-h/2)*image.height),
                                             round((x+w/2)*image.width),round((y+h/2)*image.height))))
                    xs.append(x)
        f=torch.cat([self._features("image",crops[i:i+16]) for i in range(0,len(crops),16)])
        t=self._features("text",["a photo of the "+n+"." for n in (a,b)])
        prob=(self.model.logit_scale.exp()*(f@t.T)).softmax(0)
        x=torch.tensor(xs,device=self.device);left=x[:,None]+.035<x[None,:]
        mass=prob[:,0,None]*prob[:,1][None,:]
        value=((mass[left].sum()+1e-12)/(mass[left.T].sum()+1e-12)).log().item()
        return value if side.lower()=="left" else -value
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("checkpoint");p.add_argument("image");p.add_argument("caption")
    p.add_argument("--method",choices=["local","contrast"],default="local");p.add_argument("--device",default="cpu")
    args=p.parse_args();v=SpatialVerifier(args.checkpoint,args.device)
    with Image.open(args.image) as im:score=v.score(im,args.caption,args.method)
    print(f"score={score:.6f}   match={score>0}")
