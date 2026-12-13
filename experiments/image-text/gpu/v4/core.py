"""GPU-V3: shared-identity binding, normalized truth score, reversible revision.
Scope: one directed relation or a two-edge path, oracle candidate boxes.
"""
import torch
from torch import nn
from torch.nn import functional as F


def norm(x): return F.normalize(x.float(),dim=-1)

def mask_assign(valid,k):
    n=valid.shape[1]; device=valid.device
    ix=torch.arange(n,device=device)
    m=valid[:,:,None]&valid[:,None,:]&(ix[:,None]!=ix[None,:])
    if k==2:return m
    if k==3:return m[:,:,:,None]&valid[:,None,None,:]&(ix[:,None,None]!=ix[None,None,:])&(ix[None,:,None]!=ix[None,None,:])
    raise ValueError(k)

def normalize(s,mask):
    s=s.float().masked_fill(~mask,-torch.inf)
    return s-torch.logsumexp(s.flatten(1),1).view((-1,)+(1,)*(s.ndim-1))

def assemble(unary, factors, valid):
    """One unary per variable. Relation factors are log probabilities, not arbitrary energies."""
    k=unary.shape[1]; mask=mask_assign(valid,k)
    if k==2:
        prior=unary[:,0,:,None]+unary[:,1,None,:]
        likelihood=F.logsigmoid(factors[0].float())
    elif k==3:
        prior=unary[:,0,:,None,None]+unary[:,1,None,:,None]+unary[:,2,None,None,:]
        likelihood=F.logsigmoid(factors[0].float())[:,:,:,None]+F.logsigmoid(factors[1].float())[:,None,:,:]
    else: raise ValueError(k)
    lp=normalize(prior,mask)
    joint=lp+likelihood
    log_truth=joint.flatten(1).logsumexp(1)
    return joint, log_truth, mask

def binding_loss(joint,gold):
    flat=joint.flatten(1); g=gold.flatten(1)
    if not g.any(1).all():raise ValueError('empty positive assignment')
    return (flat.logsumexp(1)-flat.masked_fill(~g,-torch.inf).logsumexp(1)).mean()

def truth_loss(log_p, y):
    # log P and log(1-P), finite around 0 and 1
    p=log_p.exp().clamp(1e-6,1-1e-6)
    return F.binary_cross_entropy(p,y.float())

def marginal(joint,k):
    p=joint.flatten(1).softmax(1).reshape_as(joint)
    return [p] if k==2 else [p.sum(3),p.sum(1)]

class Matcher(nn.Module):
    def __init__(self,d=768,h=128):
        super().__init__(); self.v=nn.Linear(d,h,bias=False); self.q=nn.Linear(d,h,bias=False)
        self.color_v=nn.Linear(d,h,bias=False); self.color_q=nn.Linear(d,h,bias=False)
    def forward(self,v,q,attr):
        s=16*torch.einsum('bkd,bnd->bkn',norm(q),norm(v))+8*torch.einsum('bkd,bnd->bkn',norm(self.q(q)),norm(self.v(v)))
        c=8*torch.einsum('bkd,bnd->bkn',norm(attr),norm(v))+8*torch.einsum('bkd,bnd->bkn',norm(self.color_q(attr)),norm(self.color_v(v)))
        return s+c*attr.ne(0).any(-1,keepdim=True)

class Binder(nn.Module):
    def __init__(self,d=768,h=128,grid=14):
        super().__init__(); self.h=h; self.grid=grid
        self.v=nn.Linear(d,h); self.r=nn.Linear(d,h); self.q=nn.Linear(d,h); self.g=nn.Linear(12,h)
        self.base=nn.Sequential(nn.Linear(6*h,h),nn.LayerNorm(h),nn.SiLU(),nn.Linear(h,1))
        self.patch=nn.Linear(d,h); self.read_q=nn.Linear(4*h,h)
        self.read=nn.Sequential(nn.Linear(5*h,h),nn.LayerNorm(h),nn.SiLU(),nn.Linear(h,1))
        self.revise=nn.GRUCell(5*h+2,h); self.delta=nn.Linear(h,1)
        nn.init.zeros_(self.delta.weight); nn.init.zeros_(self.delta.bias)
    def prepare(self,v,boxes,q,relations,patches,read=True):
        b,n,_=v.shape; h=self.h
        x=self.v(v); a=x[:,:,None].expand(-1,-1,n,-1); z=x[:,None].expand(-1,n,-1,-1)
        l=boxes[:,:,None].expand(-1,-1,n,-1); r=boxes[:,None].expand(-1,n,-1,-1)
        g=self.g(torch.cat((l,r,l-r),-1)); q=self.q(q); rel=self.r(relations)
        raw=[]; contexts=[]
        if read:
            fmap=self.patch(patches).float().reshape(b,self.grid,self.grid,h).permute(0,3,1,2)
            # Union region plus padded context region; different views of fixed image, not independent noise.
            lo=torch.minimum(l[...,:2],r[...,:2]); hi=torch.maximum(l[...,2:],r[...,2:]); span=hi-lo
            t=(torch.arange(3,device=v.device,dtype=torch.float32)+.5)/3
            yy,xx=torch.meshgrid(t,t,indexing='ij'); uv=torch.stack((xx,yy),-1)
            def samples(lo,hi):
                grid=(lo[...,None,None,:]+(hi-lo)[...,None,None,:]*uv)*2-1
                out=F.grid_sample(fmap,grid.reshape(b,n*n*3,3,2),align_corners=False,padding_mode='border')
                return out.permute(0,2,3,1).reshape(b,n,n,9,h)
            tokens=torch.cat((samples(lo,hi),samples((lo-.3*span).clamp(0,1),(hi+.3*span).clamp(0,1))),-2)
        for j in range(rel.shape[1]):
            def expand(x):return x[:,None,None].expand(-1,n,n,-1)
            p1,p2,pred=expand(q[:,j]),expand(q[:,j+1]),expand(rel[:,j])
            base=self.base(torch.cat((a,z,g,p1,p2,pred),-1)).squeeze(-1).float()
            if read:
                query=self.read_q(torch.cat((a,z,p1+p2,pred),-1)); obs=self.attend(tokens,query)
                base=base+self.read(torch.cat((a,z,g,pred,obs),-1)).squeeze(-1).float()
                contexts.append((a,z,pred,query,tokens,obs))
            raw.append(base)
        return raw,contexts
    def attend(self,tokens,q):
        w=(tokens.float()*q.float()[...,None,:]).sum(-1)/self.h**.5
        return (w.softmax(-1)[...,None]*tokens.float()).sum(-2)
    def forward(self,v,boxes,valid,q,attrs,rel,patches,matcher,rounds=1,read=True):
        unary=matcher(v,q,attrs).float(); base,ctx=self.prepare(v,boxes,q,rel,patches,read)
        factors=base; outputs=[assemble(unary,factors,valid)]; states=[]
        for c in ctx:states.append(torch.zeros_like(c[0]))
        if rounds>1 and not read:raise ValueError('revision requires evidence')
        for _ in range(1,rounds):
            marg=marginal(outputs[-1][0],q.shape[1]); factors=[]; new=[]
            for j,(a,z,r,query,tokens,obs0) in enumerate(ctx):
                p=marg[j]; context=(p[...,None]*obs0).sum((1,2),keepdim=True).expand_as(obs0)
                obs=self.attend(tokens,query+states[j]+context)
                inp=torch.cat((a,z,r,obs,context,p[...,None],base[j][...,None]),-1)
                state=self.revise(inp.reshape(-1,inp.shape[-1]),states[j].reshape(-1,self.h)).reshape_as(states[j]);new.append(state)
                factors.append(base[j]+self.delta(state).squeeze(-1).float())
            states=new;outputs.append(assemble(unary,factors,valid))
        return outputs
