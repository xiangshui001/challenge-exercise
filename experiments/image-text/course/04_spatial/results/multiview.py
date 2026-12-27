from PIL import Image
import torch
from torch.nn import functional as F
from data import store

@torch.inference_mode()
def evaluate_multiview(model,proc,cache,head,prior,data,extra,root):
    original,text=cache.features(head)
    output=[]
    for i in range(0,len(cache.images),4):
        pics=[]
        for path in cache.images[i:i+4]:
            with Image.open(path) as raw:im=raw.convert("RGB")
            w,h=im.size;cw,ch=round(w*.67),round(h*.67)
            for dx,dy in ((0,0),(1,0),(0,1),(1,1),(.5,.5)):
                x,y=round((w-cw)*dx),round((h-ch)*dy)
                pics.append(im.crop((x,y,x+cw,y+ch)))
        inp=proc(images=pics,return_tensors="pt").to("cuda");v=model.get_image_features(**inp)
        v=F.normalize((v if isinstance(v,torch.Tensor) else v.pooler_output).float(),dim=-1)
        n=len(pics)//5;output.append(F.normalize(.5*original[i:i+n]+.5*v.reshape(n,5,-1).mean(1),dim=-1))
    image=torch.cat(output)
    class Views:
        ii,ti=cache.ii,cache.ti
        def features(self,head):return image,text
    score_scale=model.logit_scale.exp();bias=model.logit_bias
    result=prior.evaluate(data,Views(),head,score_scale,bias)
    for k,rs in extra.items():
        result[k]=[]
        for i,r in enumerate(rs):
            tid=[cache.ti[r[j]] for j in ("pos","neg")]
            def score(p):return (score_scale*image[cache.ii[p]]@text[tid].T+bias).tolist()
            result[k].append(dict(id=r["id"],s=score(r["path"]),wrong=score(rs[(i+1)%len(rs)]["path"]),group=r.get("unit",r.get("stratum")),verb=r.get("verb")))
    store(root/"sc-multiview.json",result)
