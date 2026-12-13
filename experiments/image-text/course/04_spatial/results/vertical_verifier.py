"""Apply the frozen horizontal crop scorer to explicit above/below on unrotated images."""
import argparse
import re
import numpy as np
from PIL import Image
from spatial_verifier import SpatialVerifier, torch

VERTICAL=re.compile(r"^the ([^.]{1,65}?) is (above|below) the ([^.]{1,65}?)\.?$",re.I)
class AxisVerifier(SpatialVerifier):
    @torch.inference_mode()
    def score(self,image,caption,method="local"):
        caption=caption.strip()
        match=VERTICAL.fullmatch(caption)
        if not match:return super().score(image,caption,method)
        noun,side,other=match.groups();image=image.convert("RGB")
        if method=="contrast":
            opposite="below" if side.lower()=="above" else "above"
            reverse=caption[:match.start(2)]+opposite+caption[match.end(2):]
            t=self._features("text",[caption,reverse]);v=self._features("image",[image])
            logits=self.model.logit_scale.exp()*(v@t.T)
            return float(((logits[0,0]-logits[0,1])*.5).item())
        if method!="local":raise ValueError(method)
        crops=[];ys=[]
        for h,w in ((.25,.45),(.45,.70),(.65,.90)):
            for y in np.linspace(h/2,1-h/2,5):
                for x in np.linspace(w/2,1-w/2,3):
                    crops.append(image.crop((round((x-w/2)*image.width),round((y-h/2)*image.height),
                                             round((x+w/2)*image.width),round((y+h/2)*image.height))))
                    ys.append(y)
        f=torch.cat([self._features("image",crops[i:i+16]) for i in range(0,len(crops),16)])
        t=self._features("text",["a photo of the "+n+"." for n in (noun,other)])
        prob=(self.model.logit_scale.exp()*(f@t.T)).softmax(0)
        y=torch.tensor(ys,device=self.device);above=y[:,None]+.035<y[None,:]
        mass=prob[:,0,None]*prob[:,1][None,:]
        value=((mass[above].sum()+1e-12)/(mass[above.T].sum()+1e-12)).log().item()
        return value if side.lower()=="above" else -value

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("checkpoint");p.add_argument("image");p.add_argument("caption")
    p.add_argument("--method",choices=["local","contrast"],default="local");p.add_argument("--device",default="cpu")
    a=p.parse_args();verifier=AxisVerifier(a.checkpoint,a.device)
    with Image.open(a.image) as im:score=verifier.score(im,a.caption,a.method)
    print(f"score={score:.6f}   match={score>0}")
