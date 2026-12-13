"""Post-hoc access to alternative frozen nomination sources. No test labels in the source selector."""
from run import *
from itertools import product
AS=['adapted','native','roi']
TAGS=[''.join(s) for s in product('ANP',repeat=2)]
def pool(r,tag):
    original=local_ids(r)
    ex=[original[j]|{k for k,x in enumerate(r['ranks'][AS['ANP'.index(src)]][j]) if x>0}
        for j,src in enumerate(tag)]
    return {(a,b) for a in ex[0] for b in ex[1] if a!=b}
def views(ds):
    return np.array([[bool(pool(r,m)&g) for m in TAGS] for r,g in ds])
def test():
    rs,opts,old,new,risk,plans,side,sig=calculate()
    dev=rows('dev');dv=data('dev');gd=labels('dev',dv)
    dx=stack_features(dev,G.fit(data('geometry_train'))[0],True)[0]
    tx=stack_features(rs,G.fit(data('geometry_train'))[0],True)[0]
    counts=Counter(r['id'] for r in dev)
    weight=np.array([1/counts[q['id']] for q in dev])
    mis=np.array([not set(displayed(r))&g for r,g in zip(dev,gd)])
    y=views(list(zip(dv,gd)))&mis[:,None]
    # Same features and penalty, one binary output per source pair.
    classifiers=[learn(dx,col,weight) for col in y.T]
    chosen=np.stack([clf(tx) for clf in classifiers],1).argmax(1)
    ev=data('test')
    guesses=[pool(r,TAGS[i]) for r,i in zip(ev,chosen)]
    gold=labels('test',ev)
    allset=views(list(zip(ev,gold)))
    assert all(set(q[3].pool)==pool(r,'AA') for q,r in zip(opts,ev))
    index=np.arange(len(ev))
    aa=allset[:,0]
    assert all(bool(g&pred)==v for g,pred,v in zip(gold,guesses,allset[index,chosen]))
    top=plans[160,'risk_both']==3
    out=[]
    union=allset.any(1)
    for name,mask in [('all',np.ones(len(ev),bool)),('high80',top)]:
        for tag,hit in [*zip(TAGS,allset.T),('predicted',allset[index,chosen]),('union',union)]:
            out.append(dict(group=name,source=tag,n=mask.sum(),covered=(hit&mask).sum(),gain=(mask&hit&~aa).sum(),
                        lost=(mask&aa&~hit).sum(),inaccessible=(mask&~hit).sum()))
    save('source_coverage',out)
    fg=[];bucket=[];summ=[]
    for i,(r,s,g) in enumerate(zip(rs,opts,gold)):
        z=[v.choice in g for v in s];cov=[v.covers(g) for v in s]
        if z[3] and not z[0]:
            assert not cov[0]
            if cov[1] or cov[2]:reason='one_side_sufficient'
            elif any(set(v).issubset({j for p in displayed(r) for j in p}) and
                v[0] in local_ids(r)[0] and v[1] in local_ids(r)[1] for v in g):reason='cross_originals'
            else:reason='need_two_new'
        elif z[0] and not z[3]:reason='lost'
        else:reason='unchanged'
        bucket.append(reason)
        fg.append(dict(key=r['key'],image=r['id'],selected=int(top[i]),first_search=MODES[side[i]],
                   chosen=TAGS[chosen[i]],coverage='|'.join(t for t,h in zip(TAGS,allset[i]) if h),change=reason))
    save('source_cases',fg)
    for name,m in [('all',np.ones(len(ev),bool)),('high80',top)]:
        c=Counter(r for r,b in zip(bucket,m) if b)
        summ.append(dict(group=name,n=m.sum(),**{k:c[k] for k in
             ('one_side_sufficient','cross_originals','need_two_new','lost','unchanged')}))
    save('why_two',summ)
    print((P/'source_coverage.csv').read_text());print((P/'why_two.csv').read_text())
if __name__=='__main__':test()
