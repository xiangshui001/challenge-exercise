import unittest
from types import SimpleNamespace
import torch
from core import assemble, Binder, Matcher
from diagnose import lexical_mask, graph_oracle, hits, pick, select_alternative, corrupt, iterate, summarize

torch.set_num_threads(1)
class Test(unittest.TestCase):
    def test_oracle_and_lexical_ambiguity(self):
        c=SimpleNamespace(rows=[{'all_edges':[[0,'holding',1],[2,'holding',3],[1,'above',3]]}]); batch=[(0,{'preds':['holding']})]
        valid=torch.ones(1,4,dtype=torch.bool);co=torch.tensor([[[1,0,1,0],[0,1,0,1]]],dtype=torch.bool)
        g=torch.zeros(1,4,4,dtype=torch.bool);g[0,0,1]=g[0,2,3]=True
        lex=lexical_mask(co,valid);self.assertEqual(int(lex.sum()),4)
        u=torch.zeros(1,2,4).masked_fill(~co,-torch.inf);f=graph_oracle(c,batch,4,'cpu');j=assemble(u,f,valid)[0]
        self.assertTrue(torch.equal(torch.isfinite(j),g));self.assertTrue(hits(j,g).all())
    def test_persistent_corruption(self):
        u=torch.zeros(1,2,3);valid=torch.ones(1,3,dtype=torch.bool);co=torch.tensor([[[1,0,1],[0,1,0]]],dtype=torch.bool)
        g=torch.zeros(1,3,3,dtype=torch.bool);g[0,0,1]=True
        f=[torch.full((1,3,3),-3.)];f[0][0,0,1]=3.;f[0][0,2,1]=0.
        j=assemble(u,f,valid)[0];eligible,alt=select_alternative(j,g,lexical_mask(co,valid));self.assertTrue(eligible.item());self.assertEqual(alt.tolist(),[[2,1]])
        bad=corrupt(f,pick(j),alt,eligible,8.);self.assertFalse(hits(assemble(u,bad,valid)[0],g).item())
        # Zero learned residual cannot undo intervention just by increasing rounds.
        net=Binder(12,16,4);ctx=[(torch.zeros(1,3,3,16),)*4+(torch.zeros(1,3,3,18,16),torch.zeros(1,3,3,16))]
        out=iterate(net,u,bad,ctx,valid,rounds=4)
        self.assertTrue(all(torch.equal(out[0][0],x[0]) for x in out));self.assertTrue(torch.equal(f[0][0,0,1],torch.tensor(3.)))
    def test_native_equivalence(self):
        torch.manual_seed(2);net=Binder(12,16,4);m=Matcher(12,16);v=torch.randn(2,4,12);q=torch.randn(2,3,12);attrs=torch.zeros_like(q);rel=torch.randn(2,2,12);patch=torch.randn(2,16,12);boxes=torch.rand(2,4,4).sort(dim=-1).values;valid=torch.ones(2,4,dtype=torch.bool)
        torch.nn.init.normal_(net.delta.weight,std=.1)
        with torch.no_grad():
            f,c=net.prepare(v,boxes,q,rel,patch,True);a=iterate(net,m(v,q,attrs),f,c,valid,4);b=net(v,boxes,valid,q,attrs,rel,patch,m,4)
            for x,y in zip(a,b):torch.testing.assert_close(x[0],y[0]);torch.testing.assert_close(x[1],y[1])
if __name__=='__main__':unittest.main(verbosity=2)
