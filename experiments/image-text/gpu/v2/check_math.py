"""Check the mathematical invariants independently of model accuracy."""
from itertools import product

import torch

from joint import distribution, join, objective, pair_mask


def main():
    device="cuda:0" if torch.cuda.is_available() else "cpu"
    left=torch.tensor([[-2.,4.,1.],[-1.,-2.,2.],[0.,-3.,-2.]],device=device)
    right=torch.tensor([[-2.,0.,3.],[2.,-2.,1.],[0.,4.,-2.]],device=device)
    valid=torch.ones((1,3),dtype=torch.bool,device=device)
    mask=pair_mask(valid)
    a=left[None].masked_fill(~mask,-torch.inf).requires_grad_()
    b=right[None].masked_fill(~mask,-torch.inf).requires_grad_()
    scores=join(a,b)
    brute=torch.full_like(scores,-torch.inf)
    for i,j,k in product(range(3),repeat=3):
        if len({i,j,k})==3:
            brute[0,i,j,k]=left[i,j]+right[j,k]
    torch.testing.assert_close(scores,brute)
    p=distribution(scores)
    torch.testing.assert_close(p.sum(),torch.ones((),device=device))
    assert (p[torch.isfinite(scores)]>0).all() and not p[~torch.isfinite(scores)].any()
    gold=torch.zeros_like(scores,dtype=torch.bool)
    gold[0,0,1,2]=True
    gold[0,1,0,2]=True
    loss=objective(scores,gold)
    torch.testing.assert_close(loss,-p[gold].sum().log())
    loss.backward()
    assert torch.isfinite(a.grad).all() and torch.isfinite(b.grad).all()
    old=p.flatten().argmax()
    upgraded=scores.detach().clone()
    candidate=(0,2,0,1)
    assert torch.isfinite(upgraded[candidate]) and p[candidate]<p.flatten()[old]
    upgraded[candidate]+=20
    assert torch.unravel_index(upgraded.argmax(),upgraded.shape)==candidate
    print("Exact shared-variable joint support, normalization, multi-gold gradient and re-entry passed.")


if __name__=="__main__":
    main()
