import unittest, torch
from core import Matcher,Binder,assemble
from v4 import choose_training_alternative,local_relation_loss,repair_objective
from diagnose import corrupt,iterate

torch.set_num_threads(1)
class TestV4(unittest.TestCase):
    def test_alternative(self):
        g=torch.zeros(1,3,3,dtype=torch.bool);g[0,0,1]=True
        j=torch.tensor([[[0.,2.,3.],[4.,0.,0.],[1.,5.,0.]]]);co=torch.tensor([[[1,0,1],[0,1,0]]],dtype=torch.bool);v=torch.ones(1,3,dtype=torch.bool)
        good,bad,ok,lex=choose_training_alternative(j,g,co,v);self.assertEqual(good.tolist(),[[0,1]]);self.assertEqual(bad.tolist(),[[2,1]]);self.assertTrue(ok.item() and lex.item())
    def test_relation_supervision(self):
        x=torch.zeros(1,3,3,requires_grad=True);g=torch.zeros_like(x,dtype=torch.bool);g[0,0,1]=True
        boxes=torch.tensor([[[0.,0.,.2,.2],[.5,0.,.7,.2],[.1,0.,.3,.2]]]);valid=torch.ones(1,3,dtype=torch.bool);inp=(None,boxes,valid,None,None,None,None)
        loss=local_relation_loss([x],g,inp,[(0,{'preds':['left of']})]);loss.backward();self.assertLess(x.grad[0,0,1].item(),0);self.assertGreater(x.grad[0,1,0].item(),0);self.assertEqual(x.grad[0,0,2].item(),0)
        x.grad=None;local_relation_loss([x],g,inp,[(0,{'preds':['holding']})]).backward();self.assertEqual(x.grad[0,1,0].item(),0)
    def test_persistent_and_gradient(self):
        torch.manual_seed(9);n=4;d=12;h=16;k=3
        m=Matcher(d,h);b=Binder(d,h,grid=4);v=torch.randn(2,n,d);boxes=torch.rand(2,n,4);boxes=torch.cat((torch.minimum(boxes[...,:2],boxes[...,2:]),torch.maximum(boxes[...,:2],boxes[...,2:])),dim=-1);valid=torch.ones(2,n,dtype=torch.bool);q=torch.randn(2,k,d);attrs=torch.zeros_like(q);r=torch.randn(2,2,d);p=torch.randn(2,16,d);inp=(v,boxes,valid,q,attrs,r,p);g=torch.zeros(2,n,n,n,dtype=torch.bool);g[:,0,1,2]=True;co=torch.ones(2,k,n,dtype=torch.bool)
        m.requires_grad_(False);b.requires_grad_(False);b.revise.requires_grad_(True);b.delta.requires_grad_(True);old={k:v.clone() for k,v in b.state_dict().items()};opt=torch.optim.Adam([p for p in b.parameters() if p.requires_grad],lr=.01)
        for _ in range(3):
            opt.zero_grad();loss,stats=repair_objective(b,m,inp,g,co,4,4.);self.assertTrue(torch.isfinite(loss));loss.backward();opt.step()
        changed=[k for k,x in b.state_dict().items() if not torch.equal(x,old[k])];self.assertTrue(any(k.startswith('revise.') for k in changed));self.assertTrue(all(k.startswith(('revise.','delta.')) for k in changed))
        u=m(v,q,attrs);f,ctx=b.prepare(v,boxes,q,r,p,True);bad=corrupt(f,torch.tensor([[0,1,2]]*2),torch.tensor([[3,1,2]]*2),torch.ones(2,dtype=torch.bool),4.)
        with torch.no_grad():b.delta.weight.zero_();b.delta.bias.zero_()
        outs=iterate(b,u,bad,ctx,valid,rounds=4);self.assertTrue(all(torch.equal(outs[0][0],o[0]) for o in outs))
if __name__=='__main__':unittest.main(verbosity=2)
