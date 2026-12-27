from retention import *

def answers(record):
    state,choices,_=record
    return {**state.answers,**{k:state.answers[u] for k,u in choices.items()}}
def vector(p,gd):
    return np.array([a in g for a,g in zip(p,gd)])
def summary(new,old,gd):
    x=vector(new,gd);y=vector(old,gd)
    return dict(changed=sum(u!=v for u,v in zip(new,old)),**compare(x,y),**interval(x,y))
def stem(q,rep,j):
    return dict(split=rep,first=ROLE[j],key=q['key'])
def trajectory(records):
    body=''.join('|'.join((ROLE[j],a.key,PATHS[a.route],pair(a.answers['keep']),pair(a.answers['clear'])))+'\n'
       for j in [0,1] for a,_,_ in records[0,j])
    assert hashlib.sha256(body.encode()).hexdigest()==(P/'round8.sha256').read_text().strip()
def uniform_random(base,selected,gs):
    # Exact distribution over assignments with the same keep count on the disagreement set.
    keep=vector([s.answers['keep'] for s,_,_ in base],gs)
    clear=vector([s.answers['clear'] for s,_,_ in base],gs)
    real=vector(selected,gs)
    movable=np.array([s.different() for s,_,_ in base])
    n=int(movable.sum());k=sum(s.different() and choice==s.answers['keep'] for (s,_,_),choice in zip(base,selected))
    plus=int((keep&~clear).sum());minus=int((clear&~keep).sum())
    from math import comb
    hist=Counter()
    for a in range(plus+1):
        for b in range(minus+1):
            if 0<=k-a-b<=n-plus-minus:
                hist[int(clear.sum())+a-b]+=comb(plus,a)*comb(minus,b)*comb(n-plus-minus,k-a-b)
    total=comb(n,k);assert sum(hist.values())==total
    return dict(changed_pool=n,keep_n=k,clear_wins=minus,keep_wins=plus,real=real.sum(),random_expected=rnd(sum(s*c for s,c in hist.items())/total),
                prob_ge_observed=rnd(sum(c for s,c in hist.items() if s>=real.sum())/total))

def bounds(s,r):
    # Intersect the affine scores for t in [0,1]. The best zero-slope line dominates all other constants.
    slope=s.early+s.late;base=s.baseline
    moving=np.flatnonzero(slope!=0).tolist()
    flat=np.flatnonzero(slope==0)
    if len(flat):moving.append(int(flat[np.argmax(base[flat])]))
    cuts={0.,1.}
    for i in moving:
        for k in moving:
            if slope[k]!=slope[i]:
                v=(base[i]-base[k])/(slope[k]-slope[i])
                if 0<v<1:cuts.add(float(v))
    cuts=sorted(cuts)
    # Open intervals + the two endpoints, no credit for an isolated interior tie.
    choices={s.answers['clear'],s.answers['keep']}
    for lo,hi in zip(cuts,cuts[1:]):
        if hi-lo>1e-12:choices.add(best(r,s.pool,base+((lo+hi)/2)*slope)[0])
    return choices
def main():
    w,gw,dev,gd,raw=prep();rs=rows('test');n=len(rs)
    assert len(set(r['id'] for r in rs))==n==320
    assert not {r['id'] for r in rs}&{r['id'] for r in dev+data('geometry_train')}
    records={};counter={};stats=[];logs=[];goals=[]
    for rep in range(5):
        router,ex=training(dev,gd,raw,gw,rep)
        for j in (0,1):
            gate,stat=gate_fit(dev,gd,ex,j,rep);stats.append(stat)
            seq=[inference(r,w,gw,router,gate,j) for r in rs]
            control=[inference(r,w,gw,router,gate,j,True) for r in rs]
            records[rep,j]=seq;counter[rep,j]=control
            for r,(s,act,gain),(alt,_,_) in zip(rs,seq,control,strict=True):
                logs.append(dict(**stem(r,rep,j),route=PATHS[s.route],temporary=pair(s.cur),
                    keep=pair(s.answers['keep']),clear=pair(s.answers['clear']),**act,
                    pre_gain=rnd(gain[0]),post_gain=rnd(gain[1]),review_gain=rnd(gain[2]) if s.different() else '',
                    alt_route=PATHS[alt.route],alt_temporary=pair(alt.cur),alt_clear=pair(alt.answers['clear'])))
            if rep==0:
                for i,trial in enumerate(ex):
                    for t in trial[j]:
                        a=t.answers
                        goals.append(dict(key=t.key,id=dev[i]['id'],first=ROLE[j],route=PATHS[t.route],
                          changed=int(t.different()),keep_correct=int(a['keep'] in gd[i]),clear_correct=int(a['clear'] in gd[i])))
        print('fit',rep,flush=True)
    trajectory(records)
    save('training',stats);save('training_paths',goals);save('decisions',logs)
    gold=labels('test',rs)
    main_results=[];paired=[];ceil=[];individual=[];random=[];history=[];time=[];detail=[]
    for (rep,j),seq in records.items():
        prefix=dict(split=rep,first=ROLE[j])
        ctl=counter[rep,j]
        choices={k:[answers(ex)[k] for ex in seq] for k in answers(seq[0])}
        for name,vs in choices.items():
            selected=Counter(a[name] for s,a,_ in seq) if name not in ACTIONS else Counter({name:n})
            main_results.append(dict(**prefix,method=name,**{a:selected[a] for a in SIX},
                 fractional=sum(selected[k] for k in TIED[1:-1]),**summary(vs,choices['clear'],gold)))
            if name in ('review','pre','post'):
                random.append(dict(**prefix,policy=name,**uniform_random(seq,vs,gold)))
        for new,old in [('review','keep'),('review','constant'),('review','post'),('review','pre'),
             ('clear','keep'),('drop_first','drop_last'),('drop_first','keep'),('drop_last','keep'),('forget_first_and_clear','clear'),
             ('six','review'),('four','review')]:
            paired.append(dict(**prefix,method=new,reference_method=old,**summary(choices[new],choices[old],gold)))
        levels={'binary':('clear','keep'),'four':FOUR,'six':SIX,'grid':TIED}
        for name,opts in levels.items():
            upper=sum(any(choices[p][i] in g for p in opts) for i,g in enumerate(gold))
            ceil.append(dict(**prefix,options=name,right=upper,extra_over_clear=upper-vector(choices['clear'],gold).sum()))
        coeff=[bounds(x[0],q) for x,q in zip(seq,rs)]
        score=sum(bool(v&g) for v,g in zip(coeff,gold))
        ceil.append(dict(**prefix,options='common_continuous',right=score,extra_over_clear=score-vector(choices['clear'],gold).sum()))
        altered=sum(z[0].cur!=v[0].cur for z,v in zip(seq,ctl))
        moved=sum(z[0].route!=v[0].route for z,v in zip(seq,ctl))
        for a in ('clear','keep'):
            new=[s.answers[a] for s,_,_ in ctl]
            assert all(x[0].route!=y[0].route or x[0].answers[a]==y[0].answers[a] for x,y in zip(seq,ctl))
            history.append(dict(**prefix,terminal=a,temporary_changed=altered,route_changed=moved,**summary(new,choices[a],gold)))
        for i,((s,act,gain),r,g) in enumerate(zip(seq,rs,gold)):
            h=s.answers;old=h['keep'];off=h['clear']
            position='keep' if old in g and off not in g else 'clear' if old not in g and off in g else 'neutral'
            first_effect=np.max(np.abs(s.early-s.late))>1.e-10
            time.append(dict(**prefix,key=r['key'],route=PATHS[s.route],contrast=position,different_terms=int(first_effect),
                       changed=int(old!=off),different_single=int(h['drop_first']!=h['drop_last']),
                       correct_first_dropped=int(h['drop_first'] in g),correct_last_dropped=int(h['drop_last'] in g)))
            if rep:continue
            individual.append(dict(first=ROLE[j],key=r['key'],image=r['id'],subject=r['names'][0],relation=r['predicates'][0],
                 object=r['names'][1],attrs=json.dumps(r['attrs']),B=pair(r['B'][0]),R=pair(r['R'][0]),gold='|'.join(pair(t) for t in sorted(g)),
                 route=PATHS[s.route],temp=pair(s.cur),case=position,changed=int(old!=off),review_action=act['review'],
                 **{k:pair(v[i]) for k,v in choices.items()},**{'ok_'+k:int(v[i] in g) for k,v in choices.items()},
                 continuous_answers='|'.join(pair(t) for t in sorted(coeff[i]))))
            if s.different():
                for name in ('keep','clear'):
                    k=s.pool.index(h[name])
                    detail.append(dict(first=ROLE[j],key=s.key,route=PATHS[s.route],winner=name,box=pair(h[name]),correct=int(h[name] in g),
                       base=rnd(s.baseline[k]),early_joint=rnd(s.early[k]),later_joint=rnd(s.late[k]),
                       total=rnd(s.baseline[k]+s.early[k]+s.late[k]),gate=act['review'],gain=rnd(gain[2])))
    for f,d in [('results',main_results),('contrasts',paired),('ceilings',ceil),('cases',individual),
                ('matched_random',random),('early_intervention',history),('chronology',time),('disagreement_scores',detail)]:save(f,d)
    print('Matched all 640 original routes, kept and cleared answers.')
if __name__=='__main__':main()
