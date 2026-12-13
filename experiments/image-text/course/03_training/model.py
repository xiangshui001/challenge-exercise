"""Reuse the last native SigLIP blocks; cache only identical frozen computations."""
import copy
import torch
from torch import nn
from torch.nn import functional as F
from PIL import Image

class Heads(nn.Module):
    def __init__(self,model):
        super().__init__()
        image=model.vision_model;text=model.text_model
        self.iv=copy.deepcopy(image.encoder.layers[-1]);self.inorm=copy.deepcopy(image.post_layernorm)
        self.ipool=copy.deepcopy(image.head);self.tv=copy.deepcopy(text.encoder.layers[-1])
        self.tnorm=copy.deepcopy(text.final_layer_norm);self.tpool=copy.deepcopy(text.head)

    def visual(self,x):
        return F.normalize(self.ipool(self.inorm(self.iv(x,None))).float(),dim=-1)

    def text(self,x,mask):
        additive=None
        if mask is not None:
            additive=torch.zeros((len(x),1,x.shape[1],x.shape[1]),device=x.device,dtype=x.dtype)
            additive.masked_fill_(~mask[:,None,None,:],torch.finfo(x.dtype).min)
        last=self.tv(x,additive)[:,-1]
        return F.normalize(self.tpool(self.tnorm(last)).float(),dim=-1)

class Cache:
    def __init__(self,model,proc,pictures,sentences):
        self.images=sorted(set(pictures));self.texts=sorted(set(sentences))
        self.ii={s:i for i,s in enumerate(self.images)};self.ti={s:i for i,s in enumerate(self.texts)}
        self.v,_,self.vtest=self.encode(model,proc,True)
        self.t,self.mask,self.ttest=self.encode(model,proc,False)

    @torch.no_grad()
    def encode(self,model,proc,visual):
        values=self.images if visual else self.texts
        branch=model.vision_model if visual else model.text_model
        hidden=[];masks=[];checks=[];bs=16 if visual else 48
        def capture(module,args,kwargs):
            hidden.append(args[0].detach())
            mask=args[1] if len(args)>1 else kwargs.get("attention_mask")
            if mask is not None:masks.append(mask[:,0,0,:].eq(0).clone())
        hook=branch.encoder.layers[-1].register_forward_pre_hook(capture,with_kwargs=True)
        try:
            for i in range(0,len(values),bs):
                v=values[i:i+bs]
                if visual:
                    ims=[]
                    for path in v:
                        with Image.open(path) as im:ims.append(im.convert("RGB"))
                    inputs=proc(images=ims,return_tensors="pt").to("cuda")
                    direct=model.get_image_features(**inputs)
                else:
                    inputs=proc(text=v,return_tensors="pt",padding="max_length",max_length=64,truncation=True).to("cuda")
                    direct=model.get_text_features(**inputs)
                if i==0:
                    vec=direct if isinstance(direct,torch.Tensor) else direct.pooler_output
                    checks=F.normalize(vec.float(),dim=-1).detach()[:3]
        finally:hook.remove()
        return torch.cat(hidden),torch.cat(masks) if masks else None,checks

    def text(self,head,idx):
        return head.text(self.t[idx],None if self.mask is None else self.mask[idx])

    @torch.no_grad()
    def check(self,head):
        torch.testing.assert_close(head.visual(self.v[:3]),self.vtest,atol=.00002,rtol=.0003)
        torch.testing.assert_close(self.text(head,slice(0,3)),self.ttest,atol=.00002,rtol=.0003)

    @torch.no_grad()
    def features(self,head):
        image=torch.cat([head.visual(chunk) for chunk in self.v.split(32)])
        text=torch.cat([self.text(head,slice(i,i+64)) for i in range(0,len(self.t),64)])
        return image,text
