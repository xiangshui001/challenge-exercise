"""Cross-check the counterfactual replay with a two-call online implementation."""
from run import *

class Restricted:
    def __init__(self,row,authorized):
        self.source=row
        self.allowed=authorized
        self.log=''
    def __getitem__(self,k):
        if k in ('B','names','attrs','predicates','boxes'):return self.source[k]
        assert k in tuple(ROLES) and self.allowed[len(self.log):len(self.log)+1]==k
        self.log+=k
        return self.source[k]

def streaming(masked,w,rules,gates,name):
    r=Reader(masked,budget=2)
    b=r.initial;obs={}
    mode,first=name.split('_')
    x=init_features(b)
    if mode=='pre':
        pair_name=choose(gates['pre'](x),first)
        obs[first]=r.read(first)
    else:
        obs[first]=r.read(first)
        y=feedback(b,first,obs[first])
        pair_name=choose(gates[first](np.r_[x,y]),first)
    second=pair_name.replace(first,'')
    obs[second]=r.read(second)
    assert len(r.log)==2
    mem=remember(b,obs,w)
    return mem,decide(mem,rules[pair_name])

def verify():
    for line in (P/'INPUTS.sha256').read_text().splitlines():
        sha,f=line.split()
        assert hashlib.sha256((P/f).read_bytes()).hexdigest()==sha
    dev=data('dev');rows=data('test')
    gd=labels('dev',dev)
    prep=[list(blocks(r,g)) for r,g in zip(dev,gd)]
    w=fit_decoder(prep,np.arange(len(dev)))
    rules,gates=oof(dev,gd,prep,0)
    decisions={(q['key'],q['path']):q for q in read('decisions.csv')}
    assert len(decisions)==320*11
    history=[];check=0
    for r in rows:
        for mode in ['pre','active']:
            for a in ROLES:
                name=mode+'_'+a
                prior=decisions[r['key'],name]
                masked=Restricted(r,prior['sequence'])
                mem,actions=streaming(masked,w,rules,gates,name)
                assert masked.log==prior['sequence']
                assert all(ACTIONS[k]==prior[m] for m,k in actions.items())
                history.append('|'.join((r['key'],name,masked.log,pair(mem.options[0]))))
        for path in ROUTES:
            b=base(r);obs={k:r[k] for k in path};mem=remember(b,obs,w)
            reversed_path=remember(b,{k:r[k] for k in path[::-1]},w)
            assert mem.options==reversed_path.options
            for k,(c1,c2,joint) in enumerate(COEF):
                weights=w.copy()
                if 'R' in path:weights[:6]*=[c1,c1,c2,c2,joint,joint]
                assert mem.options[k]==decode(b,obs,weights)
                check+=1
    checksum=hashlib.sha256(('\n'.join(sorted(history))+'\n').encode()).hexdigest()
    assert checksum==(P/'previous.sha256').read_text().strip()
    print('Restricted replay matched all',len(history),'original routes and baseline predictions.')
    print(check,'counterfactual candidates verified.')
    results=read('results.csv')
    ledger={(t['key'],t['path']):t for t in read('candidates.csv')}
    for q in decisions.values():
        record=ledger[q['key'],canon(q['sequence'])]
        for m in METHODS:assert q['ok_'+m]==record['ok_'+q[m]]
    for d in results:
        assert int(d['fix'])-int(d['harm'])==int(d['net'])==int(d['correct'])-int(d['comparison'])
        assert sum(int(d[k]) for k in ('fix','harm','both_wrong_changed','both_valid_changed'))==int(d['changed'])
        if d['rep']=='0':
            assert sum(int(r['ok_'+d['method']]) for r in decisions.values() if r['path']==d['path'])==int(d['correct'])
    for q in read('bounds.csv'):
        assert int(q['reachable4'])==int(q['reachable2'])+int(q['extra_partial'])
        assert int(q['reachable2'])+int(q['both_fail'])==320
    for path in ('SR','OR','R','SOR'):
        for m in ('erase','margin','gate'):
            vals=[q for q in read('provenance.csv') if q['path']==path and q['method']==m]
            d=next(q for q in results if q['rep']=='0' and q['path']==path and q['method']==m)
            assert all(sum(int(v[k]) for v in vals)==int(d[k]) for k in ['fix','harm','changed'])
    assert len(read('prior22.csv'))==22*11
    assert all(q['old22']=='1' for q in read('prior22.csv'))
    print('All score, edit and routing checks passed.')
if __name__=='__main__':verify()
