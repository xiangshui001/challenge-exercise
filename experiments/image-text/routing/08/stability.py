"""Frozen route interventions. Keep or remove bonuses for the old ordered pair."""
from engine import *
RULES=('original','mixed','same','all','mixed_B','mixed_R','conflict')
def outcomes_all(r,w,gw):
    q,col=view(r,3)
    pool=options(q,col,(0,1));base=visual(q,col,pool,w,gw);out=[]
    for name in PATHS:
        p=[activate(q,w,i,SRC.index(l)) for i,l in enumerate(name)]
        parts=np.stack([x.apply(pool) for x in p])
        bonus=np.array([[s.joint*int(z==s.proposal) for z in pool] for s in p])
        different=name[0]!=name[1]
        masks=[[False]*2,[different]*2,[not different]*2,[True]*2,
               [different and c=='B' for c in name],[different and c=='R' for c in name],
               [p[0].proposal[1]!=p[1].proposal[1],p[0].proposal[0]!=p[1].proposal[0]]]
        out.append([best(q,pool,base+(parts[0]-m[0]*bonus[0])+(parts[1]-m[1]*bonus[1]))[0] for m in masks])
    return out
def evaluate(tab,gold):
    return np.array([[[v in g for v in line] for line in t] for t,g in zip(tab,gold)])
def main():
    w,gw,dev,gd,raw=prep();rs=rows('test');n=len(rs);ii=np.arange(n)
    ts=[potential(r,w,gw) for r in rs];pred=[outcomes_all(r,w,gw) for r in rs]
    assert all(t.answers==tuple(z[0] for z in line) for t,line in zip(ts,pred))
    dev_pred=[None]*len(dev);fold=E.fold_for(dev,0)
    for f in range(5):
        ww=E.fit_decoder(raw,np.flatnonzero(fold!=f))
        for i in np.flatnonzero(fold==f):dev_pred[i]=outcomes_all(dev[i],ww,gw)
    dy=evaluate(dev_pred,gd)
    rows_out=[];paired=[];planned=[]
    for a,p in enumerate(PATHS):
        for k,v in enumerate(RULES):
            rows_out.append(dict(split='dev',policy=p,rule=v,**compare(dy[:,a,k],dy[:,a,0])))
    for rep in range(5):
        m=fit_models(*oof(dev,gd,raw,gw,rep))
        for j in (0,1):
            methods=policies(m,ts,j)
            planned.append((rep,j,{k:methods[k] for k in ['feedback','plan','evidence','same','late','lock','flip']}))
    gold=labels('test',rs)
    sy=evaluate(pred,gold)
    for a,p in enumerate(PATHS):
        for k,v in enumerate(RULES):
            rows_out.append(dict(split='test',policy=p,rule=v,**compare(sy[:,a,k],sy[:,a,0])))
    save('joint_fixed',rows_out)
    ablated=[];paired_no=[];specific=[];records=[];detail=[];nondiscovery=np.array([r['key']!='test-192' for r in rs])
    for rep,j,methods in planned:
        route=methods['feedback'];ix=sy[ii,route]
        for k,v in enumerate(RULES):
            records.append(dict(split=rep,first=ROLE[j],rule=v,**compare(ix[:,k],ix[:,0])))
        none=ix[:,3]
        no_joint={k:sy[ii,a,3] for k,a in methods.items()}
        no_joint.update({k:sy[:,i,3] for i,k in enumerate(PATHS)})
        for name,outputs in no_joint.items():
            a=methods[name] if name in methods else np.full(len(ii),PATHS.index(name))
            ablated.append(dict(split=rep,first=ROLE[j],method=name,**compare(outputs,sy[ii,a,0])))
            if name!='feedback':
                paired_no.append(dict(split=rep,first=ROLE[j],ref=name,**compare(none,outputs),**interval(none,outputs)))
        if rep==0:
            for i,sel in enumerate(route):
                t=pred[i][sel]
                specific.append(dict(first=ROLE[j],key=rs[i]['key'],route=PATHS[sel],**{r:pair(z) for z,r in zip(t,RULES)},
                                **{'ok_'+r:int(val) for r,val in zip(RULES,ix[i])}))
        main=ix[:,1]
        compare_to={'fixed_BR_cancel':sy[:,1,1],'fixed_RR':sy[:,3,0],'cancel_everywhere':ix[:,3],
              'conflict_only':ix[:,6],'plan_cancel':sy[ii,methods['plan'],1],'evidence_cancel':sy[ii,methods['evidence'],1]}
        for key,z in compare_to.items():
            paired.append(dict(split=rep,first=ROLE[j],ref=key,**compare(main,z),**interval(main,z)))
        detail.append(dict(split=rep,first=ROLE[j],subset='without_test_192',
                          **compare(main[nondiscovery],ix[nondiscovery,0])))
    save('all_off_results',ablated);save('all_off_paired',paired_no);save('joint_cases',specific)
    save('joint_folds',records);save('joint_paired',paired);save('without_discovery',detail)
    print('Frozen-route sensitivity across five development assignments verified.')
if __name__=='__main__':main()
