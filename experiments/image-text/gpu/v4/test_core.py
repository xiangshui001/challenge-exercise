import itertools, unittest
import torch
from core import *
from train import make_query, inverse_negative, match_loss

torch.set_num_threads(1)
class Test(unittest.TestCase):
    def test_exact_join(self):
        torch.manual_seed(2)
        u=torch.randn(1,3,4);f=[torch.randn(1,4,4) for _ in range(2)];v=torch.tensor([[1,1,1,0]],dtype=torch.bool)
        j,l,m=assemble(u,f,v)
        assignments=list(itertools.permutations(range(3),3)); prior=torch.tensor([sum(float(u[0,k,a]) for k,a in enumerate(z)) for z in assignments]); prior=prior.softmax(0)
        vals=torch.tensor([float(f[0][0,a,b].sigmoid()*f[1][0,b,c].sigmoid()) for a,b,c in assignments]);self.assertTrue(torch.allclose(l.exp(),(prior*vals).sum()[None],atol=1e-6));self.assertEqual(int(m.sum()),6)
        for z,p,w in zip(assignments,prior,vals):self.assertAlmostEqual(float(j[(0,*z)].exp()),float(p*w),places=6)
    def test_offsets_and_truth(self):
        u=torch.randn(2,2,4);f=torch.zeros(2,4,4);v=torch.ones(2,4,dtype=torch.bool)
        j,l,_=assemble(u,[f],v);jj,ll,_=assemble(u+torch.tensor([2.,-4.])[None,:,None],[f],v);self.assertTrue(torch.allclose(j,jj,atol=1e-6));self.assertTrue(torch.allclose(l,ll,atol=1e-6));self.assertTrue(torch.allclose(l.exp(),torch.full((2,),.5),atol=1e-6))
        _,lp,_=assemble(u,[f+4],v);_,ln,_=assemble(u,[f-4],v);self.assertTrue((lp>l).all() and (ln<l).all());self.assertLess(float(truth_loss(lp,torch.ones(2))),float(truth_loss(ln,torch.ones(2))))
    def test_geometry_negative(self):
        row=dict(names=['man','bag','man'],attributes=[[],[],[]],boxes=[[0,0,.1,.1],[.5,0,.6,.1],[.8,0,.9,.1]],all_edges=[[0,'left of',1]])
        q=make_query(row,[row['all_edges'][0]]);self.assertIsNone(inverse_negative(row,q));row['names'][2]='dog';q=make_query(row,[row['all_edges'][0]]);self.assertEqual(inverse_negative(row,q)['preds'],['right of'])
    def test_gradient_and_revision(self):
        torch.manual_seed(5); d=12; h=16; b=2;n=4;k=3
        m=Matcher(d,h);net=Binder(d,h,grid=4);v=torch.randn(b,n,d);boxes=torch.rand(b,n,4);boxes=torch.cat((torch.minimum(boxes[...,:2],boxes[...,2:]),torch.maximum(boxes[...,:2],boxes[...,2:])),dim=-1);valid=torch.tensor([[1,1,1,0],[1,1,1,1]],dtype=torch.bool);q=torch.randn(b,k,d);a=torch.zeros_like(q);rel=torch.randn(b,k-1,d);patches=torch.randn(b,16,d);args=(v,boxes,valid,q,a,rel,patches,m)
        gold=torch.zeros(b,n,n,n,dtype=torch.bool);gold[:,0,1,2]=True
        off=net(*args,rounds=1);on=net(*args,rounds=4);self.assertTrue(torch.equal(off[0][0],on[0][0]));self.assertTrue(torch.equal(on[0][0],on[-1][0]))
        old=net.delta.weight.detach().clone();opt=torch.optim.Adam(net.parameters(),lr=.01)
        for _ in range(4):
            opt.zero_grad();res=net(*args,rounds=4);loss=sum(binding_loss(j,gold)+truth_loss(l,torch.ones(b)) for j,l,_ in res);loss.backward();self.assertTrue(all(torch.isfinite(p.grad).all() for p in net.parameters() if p.grad is not None));opt.step()
        self.assertFalse(torch.equal(old,net.delta.weight));self.assertGreater(float(net.revise.weight_ih.grad.abs().sum()),0);self.assertFalse(torch.allclose(net(*args,rounds=4)[0][0],net(*args,rounds=4)[-1][0]))
        self.assertTrue(torch.isfinite(net(*args,rounds=8)[-1][1]).all())
    def test_match_multi_positive(self):
        m=Matcher(8,4);v=torch.randn(2,3,8);q=torch.randn(2,2,8);a=torch.zeros_like(q);valid=torch.ones(2,3,dtype=torch.bool);co=torch.tensor([[[1,1,0],[0,0,1]]]*2,dtype=torch.bool);loss=match_loss(m,(v,None,valid,q,a,None,None),co);loss.backward();self.assertTrue(torch.isfinite(loss));self.assertGreater(float(m.v.weight.grad.abs().sum()),0)
if __name__=='__main__':unittest.main(verbosity=2)
