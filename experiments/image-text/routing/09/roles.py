"""Controls with the exact same final route under both time orders."""
from experiment import *
CONFIGS=('path_S','path_O')+PATHS
def choices(s,q,w):
    a,b=PATHS[s.route]
    u,v=activate(q,w,0,SRC.index(a)),activate(q,w,1,SRC.index(b))
    hp0,hp1=[np.array([float(z==t.proposal) for z in s.pool]) for t in (u,v)]
    m0,m1=[np.array([float(z[j]==t.proposal[j])*t.match for z in s.pool]) for j,t in enumerate((u,v))]
    h0,h1=hp0*u.joint,hp1*v.joint
    assert np.allclose(h0,s.early) and np.allclose(h1,s.late)
    base=s.baseline;average=(u.joint+v.joint)*.5
    results={name:s.answers[k] for name,k in [('keep','keep'),('clear','clear'),('drop_S','drop_first'),('drop_O','drop_last')]}
    for name,inc in [
        ('drop_B',(a!='B')*h0+(b!='B')*h1),('drop_R',(a!='R')*h0+(b!='R')*h1),
        ('swap',hp0*v.joint+hp1*u.joint),('equal',(hp0+hp1)*average),
        ('equal_drop_S',hp1*average),('equal_drop_O',hp0*average),
        ('swap_drop_S',hp1*u.joint),('swap_drop_O',hp0*v.joint),
        ('forget_S',h1-m0),('forget_O',h0-m1),('shared',-m0-m1),
        ('no_match',h0+h1-m0-m1),('only_S_match',-m1),('only_O_match',-m0)]:
        results[name]=best(q,s.pool,base+inc)[0]
    assert s.answers['forget_first']==results['forget_S']
    return results
def main():
    w,gw,dev,gd,raw=prep()
    router,ex=training(dev,gd,raw,gw,0)
    gates=[gate_fit(dev,gd,ex,j,0)[0] for j in [0,1]]
    rs=rows('test');n=len(rs)
    tables={};log=[]
    for k in CONFIGS:tables[k]=[]
    for i,r in enumerate(rs):
        patterns=[]
        for code in range(4):
            x,z=[inference(r,w,gw,router,gates[j],j,force=code)[0] for j in (0,1)]
            assert x.route==z.route==code and x.pool==z.pool
            for a,b in [('keep','keep'),('clear','clear'),('drop_first','drop_last'),('drop_last','drop_first'),('half','half')]:
                assert x.answers[a]==z.answers[b]
            assert np.allclose(x.early,z.late) and np.allclose(x.late,z.early)
            out=choices(x,r,w)
            assert z.answers['forget_first']==out['forget_O']
            patterns.append(out)
            tables[PATHS[code]].append(out)
        for j,name in enumerate(['path_S','path_O']):
            activity=inference(r,w,gw,router,gates[j],j)[0]
            k=activity.route
            tables[name].append(patterns[k])
            assert activity.answers['drop_first']==patterns[k]['drop_'+ROLE[j]]
            assert activity.answers['drop_last']==patterns[k]['drop_'+ROLE[1-j]]
            s,o=PATHS[k]
            js=activate(r,w,0,SRC.index(s)).joint;jo=activate(r,w,1,SRC.index(o)).joint
            out=patterns[k]
            log.append(dict(config=name,key=r['key'],route=PATHS[k],jS=rnd(js),jO=rnd(jo),
               same_proposal=int(displayed(r)[0]==displayed(r)[1]),**{a:pair(c) for a,c in out.items()}))
    save('matched_cases',log)
    gd=labels('test',rs)
    index=np.arange(n)
    panel=[];contrast=[];source=[]
    for k,t in tables.items():
        arr={key:[r[key] for r in t] for key in t[0].keys()}
        groups={'all':index}
        if k.startswith('path'):
            path=np.array([l['route'] for l in log if l['config']==k])
            groups['mixed']=index[np.isin(path,['BR','RB'])]
            groups.update({a:index[path==a] for a in PATHS})
        for mode,ix in groups.items():
            sub=[gd[i] for i in ix]
            group={a:[v[i] for i in ix] for a,v in arr.items()}
            p=dict(config=k,subset=mode,n=len(ix))
            for name,v in group.items():
                panel.append(dict(**p,method=name,**summary(v,group['keep'],sub)))
            for a,b in [('drop_S','drop_O'),('drop_B','drop_R'),('equal_drop_S','equal_drop_O'),
                    ('swap_drop_S','swap_drop_O'),('forget_S','forget_O'),('clear','shared'),('drop_S','clear')]:
                contrast.append(dict(**p,method=a,ref=b,**summary(group[a],group[b],sub)))
    for role in ['B','R']:
        val=np.array([activate(r,w,0,SRC.index(role)).joint for r in rs])
        source.append(dict(source=role,n=len(rs),positive=int((val>0).sum()),negative=int((val<0).sum()),
                       mean=rnd(val.mean()),median=rnd(np.median(val)),mean_abs=rnd(np.abs(val).mean())))
    save('matched',panel);save('matched_contrasts',contrast);save('coefficients',source)
    print('Opposite orders verified for 1,280 fixed routes across 320 questions.')
if __name__=='__main__':main()
