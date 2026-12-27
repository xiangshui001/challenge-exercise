"""Companion tests: state-vs-routing intervention and single-pass readout."""
from pilot import *
from scipy.optimize import minimize
from scipy.special import expit
def direct(x,y):
    x=x.reshape(len(y),-1)
    z=np.column_stack([x,np.ones(len(y))])
    def loss(w):
        a=z@w
        penalty=w.copy();penalty[-1]=0
        return np.logaddexp(0.,a*(1-2*y)).sum()+.5*penalty@w,z.T@(expit(a)-y)+penalty
    opt=minimize(loss,np.zeros(z.shape[1]),jac=True,method='L-BFGS-B')
    assert opt.success
    return opt.x
def comp(spec):
    axis,seed=spec; raw,fold=load()
    recorded={}
    with (P/'predictions.csv').open() as f:
        for row in csv.DictReader(f):
            if row['axis']==axis and int(row['seed'])==seed:recorded[row['condition'],int(row['row'])]=row
    output=[]
    for mode in ['single','ref1']:
        X,y=examples(raw,axis,mode)
        alt,_=examples(raw,axis,'ref2')
        for j in range(5):
            tr=fold!=j;te=~tr;x=norm(X,tr)
            m=fit(x[tr],y[tr],seed*111+j)
            w=direct(x[tr],y[tr])
            test={mode:x[te]}
            if mode=='ref1':
                tmp=X.copy();tmp[te]=alt[te]
                test['ref2']=norm(tmp,tr)[te]
            for order,xx in test.items():
                dyn,route=forward(m,xx)
                other=xx if order=='single' else test['ref2' if order=='ref1' else 'ref1']
                assert np.array_equal(xx[:,[0,2]],other[:,[0,2]])
                odyn,opath=forward(m,other)
                swapped=forward(m,xx,'forced',opath)[0]
                direct_output=np.column_stack([xx.reshape(len(xx),-1),np.ones(len(xx))])@w
                for u,idx in enumerate(np.flatnonzero(te)):
                    saved=recorded[order,idx]
                    ok=lambda val:int((val>0)==y[idx])
                    assert ''.join(map(str,route[u]))==saved['route'] and ok(dyn[u,-1])==int(saved['dynamic'])
                    assert route[u,0]==opath[u,0]
                    output.append(dict(axis=axis,condition=order,seed=seed,row=int(idx),dynamic=ok(dyn[u,-1]),linear=ok(direct_output[u]),forced_alt_route=ok(swapped[u,-1]),other_order=ok(odyn[u,-1]),diff_r2=int(route[u,1]!=opath[u,1]),diff_r3=int(route[u,2]!=opath[u,2]),diff_path=int(np.any(route[u]!=opath[u])),answer_changed=int(ok(odyn[u,-1])!=ok(dyn[u,-1])),answer_changed_same_route=int(ok(odyn[u,-1])!=ok(dyn[u,-1]) and np.all(route[u]==opath[u])),fixed_input_gain=int(ok(dyn[u,-1])>ok(swapped[u,-1])),fixed_input_loss=int(ok(dyn[u,-1])<ok(swapped[u,-1]))))
    return output
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=3) as pool:
        data=list(itertools.chain.from_iterable(pool.map(comp,itertools.product(['LR','OU'],range(5)))))
    save('comparison_rows.csv',data)
    res=[]
    for axis,mode in itertools.product(['LR','OU'],['single','ref1','ref2']):
        rows=[q for q in data if q['axis']==axis and q['condition']==mode]
        assert len(rows)==1030
        res.append(dict(axis=axis,condition=mode,**{k:sum(q[k] for q in rows)/5 for k in list(rows[0])[4:]}))
    save('comparisons.csv',res)
    print((P/'comparisons.csv').read_text())
