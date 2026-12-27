"""Learned pair potentials and exact sum/product over a bounded shared-variable graph."""
import torch
from torch import nn
from torch.nn import functional as F

from encode_regions import region_grid


def cosine(x):
    return F.normalize(x.float(), dim=-1)


class Match(nn.Module):
    def __init__(self):
        super().__init__()
        self.visual = nn.Linear(768, 96, bias=False)
        self.lexical = nn.Linear(768, 96, bias=False)

    def forward(self, visual, lexical, paired=False):
        q, v = cosine(lexical), cosine(visual)
        a, b = cosine(self.lexical(lexical)), cosine(self.visual(visual))
        if paired:
            return 28 * (v @ q.transpose(-1,-2)) + 8 * (b @ a.transpose(-1,-2))
        return 28 * (v @ q.T) + 8 * (b @ a.T)


def pair_mask(valid):
    n = valid.shape[-1]
    return (valid[:, :, None] & valid[:, None, :] &
            ~torch.eye(n, dtype=torch.bool, device=valid.device)[None])


def join(a, b):
    """Axis order is source, shared identity, target; finite pairs can re-enter."""
    scores = a[:, :, :, None] + b[:, None, :, :]
    exclude = torch.eye(a.shape[-1], dtype=torch.bool, device=a.device)[None,:,None,:]
    return scores.masked_fill(exclude, -torch.inf)


def objective(scores, gold):
    flat = scores.flatten(1)
    positive = flat.masked_fill(~gold.flatten(1), -torch.inf)
    return (flat.logsumexp(1)-positive.logsumexp(1)).mean()


def distribution(scores):
    return scores.flatten(1).softmax(-1).view_as(scores)


class JointBinder(nn.Module):
    def __init__(self, h=64):
        super().__init__()
        self.visual = nn.Linear(768,h)
        self.text = nn.Linear(768,h)
        self.geometry = nn.Linear(12,h)
        self.bind = nn.Sequential(nn.Linear(7*h,h),nn.LayerNorm(h),nn.SiLU(),nn.Linear(h,1))
        self.patch = nn.Linear(768,h)
        self.read = nn.Sequential(nn.Linear(4*h,h),nn.LayerNorm(h),nn.SiLU(),nn.Linear(h,1))
        self.query = nn.Linear(3*h,h)
        self.revise = nn.Sequential(nn.Linear(4*h+1,h),nn.LayerNorm(h),nn.SiLU(),nn.Linear(h,1))

    def local(self, visual, boxes, valid, lexical, attrs, relation, match):
        b,n,_ = visual.shape
        x = self.visual(visual)
        text = self.text(lexical) + self.text(attrs) * attrs.ne(0).any(-1,keepdim=True)
        rel = self.text(relation)
        xa = x[:, :, None].expand(-1,-1,n,-1)
        xb = x[:, None].expand(-1,n,-1,-1)
        q1 = text[:,0,None,None].expand(-1,n,n,-1)
        q2 = text[:,1,None,None].expand(-1,n,n,-1)
        r = rel[:,None,None].expand(-1,n,n,-1)
        l, rr = boxes[:,:,None].expand(-1,-1,n,-1), boxes[:,None].expand(-1,n,-1,-1)
        geo = self.geometry(torch.cat((l,rr,l-rr),dim=-1))
        pair = self.bind(torch.cat((xa,xb,xa*xb,geo,q1,q2,r),dim=-1)).squeeze(-1).float()
        with torch.no_grad():
            lexical_scores = match(visual,lexical,paired=True) / 4
            color_scores = (cosine(visual) @ cosine(attrs).transpose(-1,-2)) * 5
            unary = lexical_scores + color_scores
        scores = (pair + unary[:,:,0,None] + unary[:,None,:,1]).masked_fill(~pair_mask(valid),-torch.inf)
        return scores, (xa,xb,r,q1,q2,l,rr)

    def evidence(self, patches, local):
        xa,xb,r,q1,q2,l,rr = local
        b,n,_,h = xa.shape
        boxes = torch.cat((torch.minimum(l[...,:2],rr[...,:2]),torch.maximum(l[...,2:],rr[...,2:])),dim=-1)
        grid = region_grid(boxes,3).reshape(b,n*n*3,3,2)
        fmap = self.patch(patches).float().reshape(b,14,14,h).permute(0,3,1,2)
        tokens = F.grid_sample(fmap,grid,padding_mode="border",align_corners=False)
        tokens = tokens.permute(0,2,3,1).reshape(b,n,n,9,h)
        q = self.query(torch.cat((r,q1,q2),dim=-1)).float()
        joint = self.read_tokens(tokens,q)
        delta = self.read(torch.cat((xa,xb,r,joint),dim=-1)).squeeze(-1).float()
        return delta, joint, tokens, q

    @staticmethod
    def read_tokens(tokens, query):
        weights = ((tokens*query[...,None,:]).sum(-1)/query.shape[-1]**.5).softmax(-1)
        return (weights[...,None]*tokens).sum(-2)

    def revise_pairs(self, base, lexical_anchor, visual, posterior):
        # Re-address over all valid pairs. The anchored update can both raise
        # a low-probability hypothesis and lower a previously winning one.
        p = posterior.float()
        anchor = lexical_anchor.float()
        visual = visual.float()
        context = (p[...,None]*visual).sum((1,2),keepdim=True).expand_as(visual)
        delta = self.revise(torch.cat((visual,context,anchor,visual-context,p[...,None]),dim=-1))
        return base + delta.squeeze(-1).float()

    def forward(self, inputs, match, mode, rounds=1):
        visual, boxes, valid, lexical, attrs, relation, patches = inputs
        base, local = self.local(visual,boxes,valid,lexical,attrs,relation,match)
        if mode == "bind":
            return base
        delta, joint, tokens, query = self.evidence(patches,local)
        score = base + delta
        if mode == "think":
            anchor = local[2] + local[3] + local[4]
            for _ in range(rounds-1):
                posterior = distribution(score)
                local_pairs = (local[0] + local[1]).float() / 2
                address = (posterior[...,None]*local_pairs).sum((1,2),keepdim=True)
                joint = self.read_tokens(tokens,query+address)
                score = self.revise_pairs(base+delta,anchor,joint,posterior)
        return score
