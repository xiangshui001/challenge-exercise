"""Check execution order, score masking and analytical gradient in the CPU replay."""
from controller import *
import controller as C
from transfer import edges
from types import SimpleNamespace
from unittest.mock import patch

def reload_saved():
    frozen=json.loads((P/'weights.json').read_text())
    assert frozen['temperature']==TEMPERATURE
    modules=[]
    for role in ROLE:
        d=frozen[role]
        args=[np.asarray(d[k]) for k in ['xstats','zstats','beta','theta']]
        modules.append(SimpleNamespace(control=Module(*args,'control')))
    return np.asarray(frozen['terminal']),np.asarray(frozen['geometry']),modules

def checked_play(r,w,gw,j,system):
    log=[];allowed=local_ids(r)
    class Guard:
        def __init__(self,i):self.i=i
        def __getitem__(self,k):
            assert ('open',self.i) in log or k in allowed[self.i]
            return r['cols'][self.i][k]
        def __iter__(self):
            assert ('open',self.i) in log
            return iter(r['cols'][self.i])
    class Sealed(Access):
        def open(self,i):
            assert (i==j and not log) or (i==1-j and len(log)==2 and log[1][0]=='route')
            log.append(('open',i))
            return super().open(i)
    orig=Module.parts
    def decide(self,obs):
        assert log==[('open',j)]
        v=orig(self,obs)
        log.append(('route',int(sum(v)>=0)))
        return v
    class Coefficients:
        def __getitem__(self,k):
            assert len(log)>=3 and log[2]==('open',1-j)
            if isinstance(k,slice):
                assert k in (slice(12,15),slice(15,18))
            else:
                src=log[1][1]
                assert len(log)==4 and k-6*src in (2*(1-j),2*(1-j)+1,4,5)
            return w[k]
    def controlled_activate(q,weights,role,src):
        assert len(log)==3 and role==1-j and src==log[1][1]
        log.append(('activate',src))
        return activate(q,weights,role,src)
    with patch.object(C,'Access',Sealed),patch.object(Module,'parts',decide),patch.object(C,'activate',controlled_activate):
        bit,pred=C.play(dict(r,cols=[Guard(0),Guard(1)]),Coefficients(),gw,j,system)
    assert log==[('open',j),('route',bit),('open',1-j),('activate',bit)]
    return SRC[bit],pair(pred)

def reference(r,w,gw,j,bit):
    # Rebuild the pool and use the original, full design matrix with masked coefficients.
    ids=[allowed|{i for i,v in enumerate(r['cols'][a]) if v>0} for a,allowed in enumerate(local_ids(r))]
    choices=sorted({(s,o) for s in ids[0] for o in ids[1] if s!=o}|set(displayed(r)))
    s,o=np.array(choices).T
    code=16*np.asarray(r['cols'][0])[s]+96*np.asarray(r['cols'][1])[o]
    for i,(a,b) in enumerate(displayed(r)):
        code+=(s==a)*4**i+(o==b)*2*4**i
    v=np.zeros_like(w);v[12:]=w[12:]
    ix=6*bit+2*(1-j);joint=6*bit+4
    v[ix:ix+2]=w[ix:ix+2];v[joint:joint+2]=.5*w[joint:joint+2]
    z=E.design(r,r,code)@v+G.geom(r['boxes'],s,o)@gw
    winner=min(range(len(z)),key=lambda i:(-z[i],r['boxes'][s[i]],r['boxes'][o[i]],i))
    return pair(choices[winner])

def check_gradient(gw):
    rs=rows('dev')[:60]
    rng=np.random.default_rng(314)
    for j in (0,1):
        obs=[open_first(r,j,gw)[0] for r in rs]
        fun,v=solve(obs,image_weights(rs),rng.integers(-1,2,len(rs)),True)
        d=1.e-6*np.eye(len(v))
        approx=np.array([(fun(v+a)[0]-fun(v-a)[0])/2.e-6 for a in d])
        diff=np.max(np.abs(approx-fun(v)[1]))
        assert len(v)==48 and diff<1.e-5
        print('Gradient',ROLE[j],len(v),'coordinates, max error',diff)

def main():
    w,gw,systems=reload_saved()
    check_gradient(gw)
    single={(r['first'],r['key']):r for r in table('cases')}
    chains={(r['first'],r['key']):r for r in table('chain_predictions') if r['method']=='control'}
    assert len(single)==640 and len(chains)==198
    for j,role in enumerate(ROLE):
        for r in rows('test'):
            c=single[role,r['key']]
            assert checked_play(r,w,gw,j,systems[j])==(c['route'],c['choice'])
            for i,k in enumerate(SRC):
                assert reference(r,w,gw,j,i)==c[k],(r['key'],role,k)
        for r in data('chain'):
            c=chains[role,r['key']]
            for i,e in enumerate(edges(r)):
                assert checked_play(e,w,gw,j,systems[j])==(c['route'][i],c[['left','right'][i]])
    print('1036 guarded single-branch calls and 1280 alternative endpoint outputs checked.')
    primary=[r for r in table('identity_conflicts') if r['first']=='S' and r['method']=='control' and r['receiving_edge']=='left']
    extra={r['key'] for r in primary if r['exact_identity']=='1' and r['exact_second']=='0'}
    assert len(primary)==30 and extra=={'chain-24','chain-38'}
    assert not any(r['exact_identity']<r['exact_second'] for r in primary)
    for c in table('chain_cases'):
        if c['key'] in extra and c['first']=='S':
            a=[r for (role,_),r in single.items() if role=='S' and r['image']==c['image']]
            assert len(a)==1
            x=a[0]
            assert c['names'].split('|')[:2]==[x['subject'],x['object']]
            assert c['predicates'].split('|')[0]==x['relation']
            assert {v.rsplit('-',1)[0] for v in c['gold'].split('|')}==set(x['gold'].split('|'))
            print('Same image, first relation and gold pair:',c['key'],x['key'])
if __name__=='__main__':main()
