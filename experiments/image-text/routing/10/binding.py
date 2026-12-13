"""Post hoc contrasting entity consistency and extra terminal expert selection."""
from transfer import *
import math
def best_middle(q,entry,left):
    by_m={}
    p,values=entry
    side=int(left)
    for e,v in values.items():
        m=e[side]
        key=(-v,tuple(q['boxes'][e[0]]),tuple(q['boxes'][e[1]]),e)
        if m not in by_m or key<by_m[m]:by_m[m]=key
    winner=p[side]
    assert p==by_m[winner][-1]
    alt=[-item[0] for m,item in by_m.items() if m!=winner]
    gap=-by_m[winner][0]-max(alt) if alt else math.inf
    return by_m,winner,gap
def constrained(q,l,r,mids):
    options=[]
    for m in mids:
        if m not in l or m not in r:continue
        p=l[m][-1][0],m,r[m][-1][1]
        options.append((l[m][0]+r[m][0],tuple(tuple(q['boxes'][i]) for i in p),p))
    return min(options)[2] if options else None
def direct(a,b):
    return (a[0],a[1],b[1]) if a[1]==b[0] else None
def force_edge(r,w,gw,j,bit):
    q,cols=view(r,3);pool,shared=common(q,cols,w,gw)
    win,v=terminal(q,shared,pool,w,j,bit)
    return win,dict(zip(pool,v))
def replay(q,w,gw,j,route):
    p=list(edges(q))
    s=[SRC.index(b) for b in route]
    a,b=[force_edge(r,w,gw,j,t) for r,t in zip(p,s)]
    l,lm,lg=best_middle(q,a,True);r,rm,rg=best_middle(q,b,False)
    mids=set(l)&set(r)
    full=constrained(q,l,r,mids)
    normal=direct(a[0],b[0])
    if lm==rm:assert normal==full
    trusted=lm if lg>=rg else rm
    out=dict(raw=normal,send_left=constrained(q,l,r,[lm]),send_right=constrained(q,l,r,[rm]),
       send_margin=constrained(q,l,r,[trusted]),two_winners=constrained(q,l,r,{lm,rm}),joint=full)
    changed=0;post=[a,b]
    if lm!=rm:
        weak=int(lg>=rg)
        candidates=[k for k in (0,1) if q[SRC[k]][0][1]==trusted]
        if len(candidates)==1 and s[weak]!=candidates[0]:
            post[weak]=force_edge(p[weak],w,gw,j,candidates[0]);changed=1
    out['reroute']=direct(post[0][0],post[1][0])
    out['reroute_joint']=constrained(q,best_middle(q,post[0],True)[0],best_middle(q,post[1],False)[0],mids)
    diagnostics=dict(lmid=lm,rmid=rm,left_gap=rnd(lg) if np.isfinite(lg) else 'inf',right_gap=rnd(rg) if np.isfinite(rg) else 'inf',
         joint_mid=full[1],joint_uses_third=int(full[1] not in {lm,rm}),extra_branch=changed)
    return out,diagnostics
def main():
    frozen=json.loads((P/'weights.json').read_text())
    w,gw=np.array(frozen['terminal']),np.array(frozen['geometry'])
    trials=data('chain')
    routes={(r['first'],r['method'],r['key']):r for r in table('chain_predictions')}
    pack={};detail=[]
    for j in (0,1):
        for method in ['fixed_B','fixed_R','margin','direct','control']:
            items=[]
            for q in trials:
                row=routes[ROLE[j],method,q['key']]
                out,d=replay(q,w,gw,j,row['route'])
                assert row['joined']==pair(out['joint']) and row['direct']==(pair(out['raw']) if out['raw'] else '')
                items.append((out,d))
                detail.append(dict(first=ROLE[j],method=method,key=q['key'],route=row['route'],**d,
                                   **{k:pair(v) if v else '' for k,v in out.items()}))
            pack[j,method]=items
    save('message_cases',detail)
    gold=labels('chain',trials);old={r['id'] for r in rows('test')}
    independent=np.array([r['id'] not in old for r in trials]);scores=[];pairs=[]
    for (j,method),items in pack.items():
        success={k:np.array([state[k] in g for (state,d),g in zip(items,gold)]) for k in items[0][0]}
        extra=np.array([d['extra_branch'] for o,d in items])
        third=np.array([d['joint_uses_third'] for o,d in items])
        for label,mask in [('all',np.ones(len(gold),bool)),('disjoint',independent),('overlap',~independent)]:
            header=dict(first=ROLE[j],method=method,group=label,n=mask.sum())
            scores.append(dict(**header,**{k:int(v[mask].sum()) for k,v in success.items()},
                   using_new_middle=(third&mask).sum(),correct_new_middle=(third&mask&success['joint']).sum(),
                   extra_activations=extra[mask].sum()))
            for k,v in success.items():
                if k=='joint':continue
                pairs.append(dict(**header,policy=k,**compare(v[mask],success['joint'][mask])))
    save('message_summary',scores);save('message_paired',pairs)
    print('Reproduced 990 joint predictions via per-middle maximization.')
if __name__=='__main__':main()
