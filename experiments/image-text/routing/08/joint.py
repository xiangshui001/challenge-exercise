"""Subtract obsolete joint terms only at terminal scoring of mixed-source schedules."""
from engine import *
from dataclasses import replace
def rerank(r,w,gw):
    q,cols=view(r,3);pool=options(q,cols,(0,1))
    shared=visual(q,cols,pool,w,gw)
    result=[];log=[]
    for name in PATHS:
        ps=[activate(q,w,k,SRC.index(l)) for k,l in enumerate(name)]
        solos=[replace(p,joint=0.) for p in ps]
        alternate=ps if name[0]==name[1] else solos
        old=final(q,pool,shared,ps);new=final(q,pool,shared,alternate)
        result.append((old,new))
        if name in ['BR','RB']:
            a,b=[u.apply(pool) for u in solos]
            e1,e2=[u.apply(pool) for u in ps]
            for k,p in enumerate(pool):
                log.append(dict(key=r['key'],route=name,candidate=pair(p),shared=rnd(shared[k]),subject=rnd(a[k]),
                     object=rnd(b[k]),S_joint=rnd(e1[k]-a[k]),O_joint=rnd(e2[k]-b[k]),
                     original=rnd(shared[k]+e1[k]+e2[k]),removed=rnd(shared[k]+a[k]+b[k]),
                     old_top=int(p==old),new_top=int(p==new)))
    return result,log
def main():
    w,gw,dev,gd,raw=prep();rs=rows('test');ix=np.arange(len(rs));N=len(rs)
    estimates=[];log=[]
    for r in rs:
        pred,a=rerank(r,w,gw);estimates.append(pred);log+=a
    save('candidate_terms',log)
    schedules=table('schedule');rev=table('revision_cases')
    actions={('fixed',code):np.full(N,k) for k,code in enumerate(PATHS)}
    for j in ROLE:
        for strategy in ['plan','evidence','feedback','late']:
            actions[j,strategy]=np.array([PATHS.index(r[strategy]) for r in schedules if r['first']==j])
        actions[j,'revise_feedback']=np.array([PATHS.index(r['revise_feedback']) for r in rev if r['first']==j])
    gold=labels('test',rs)
    y=np.array([[[p in g for p in ends] for ends in record] for record,g in zip(estimates,gold)])
    assert np.array_equal(y[:,[0,3],0],y[:,[0,3],1])
    report=[];cases=[]
    for (j,k),a in actions.items():
        new=y[ix,a,1];old=y[ix,a,0]
        changes=np.array([t[v][0]!=t[v][1] for t,v in zip(estimates,a)])
        report.append(dict(first=j,policy=k,mixed=((a==1)|(a==2)).sum(),changed=changes.sum(),**compare(new,old),**interval(new,old)))
        for i in np.flatnonzero(changes):
            before,after=estimates[i][a[i]]
            cases.append(dict(first=j,policy=k,key=rs[i]['key'],route=PATHS[a[i]],old=pair(before),new=pair(after),
                              before_ok=int(old[i]),after_ok=int(new[i]),gold='|'.join(pair(t) for t in sorted(gold[i]))))
    caps=[]
    for i,k in enumerate(['original','cancel_joint']):
        z=y[:,:,i];pure=z[:,[0,3]].any(1);mixed_only=z.any(1)&~pure
        caps.append(dict(variant=k,pure=pure.sum(),all_paths=z.any(1).sum(),only_mixed=mixed_only.sum(),
              keys='|'.join(r['key'] for r,b in zip(rs,mixed_only) if b),newly_reachable=(z.any(1)&~y[:,:,0].any(1)).sum(),
              lost=(~z.any(1)&y[:,:,0].any(1)).sum()))
    save('joint_results',report);save('joint_changes',cases);save('joint_bounds',caps)
    print('Tracked',len(log),'candidate decompositions.')
if __name__=='__main__':main()
