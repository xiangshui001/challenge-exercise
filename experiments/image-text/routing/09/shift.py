"""Offset stress test on intermediate readouts. Never change the final logits."""
from experiment import *
def feature_drop(dev,gd,ex,gw,j):
    x=np.stack([local_features(r,gw)[0] for r in dev])
    y=np.array([[s.answers['keep'] in g for s in z[j]] for z,g in zip(ex,gd)])
    target=y-y.mean(1,keepdims=True);ids=[r['id'] for r in dev]
    return [make_fit(np.c_[x,np.stack([np.delete(z[j][path_id(j,a,0)].pre[-17:],5) for z in ex])],target,ids) for a in [0,1]]
def play_shift(r,w,gw,m,fitted,j):
    x=local_features(r,gw)[0]
    bank=Access(r,(j,1-j));q=bank.q;cols=list(bank.local)
    a,default=divmod(int(LINKS[j,arg(m['plan'](x))]),2)
    u=activate(q,w,j,a);cols[j]=bank.open(j)
    pool=options(q,cols,[j]);z=visual(q,cols,pool,w,gw)
    h=column(q,j,cols[j])
    top,sig=observe(q,cols,pool,z,u)
    neutral,s0=observe(q,cols,pool,z,replace(u,match=0.,joint=0.))
    def gap_only(vals):
        out=fitted[a](np.r_[x,h,vals[1:]])
        return out[path_id(j,a,1)]-out[path_id(j,a,0)]
    def predict(vals):
        return delta(m,j,a,'feedback',x,h,vals)
    d={'normal':predict(sig),'no_absolute':gap_only(sig),'shared_only':predict(s0),
        'only_peak_changed':predict(np.r_[s0[0],sig[1:]]),
        'only_relative_changed':predict(np.r_[sig[0],s0[1:]])}
    for name,offset in [('minus_one',-1.),('plus_one',1.)]:
        # Explicit shift and independent check of downstream feature equality.
        cur,other=observe(q,cols,pool,z+offset,u)
        assert cur==top and np.allclose(other[1:],sig[1:],atol=1e-11,rtol=0.)
        assert abs(other[0]-sig[0]-offset)<1.e-11
        changed=sig.copy();changed[0]+=offset
        assert abs(gap_only(changed)-gap_only(sig))<1.e-12
        d[name]=predict(changed)
    pick={k:int(v>=0) for k,v in d.items()}
    pick['original_margin']=int(q['R'][1]>q['B'][1])
    k=1-j
    rank=lambda choice:cols[k][q[choice][0][k]] or 6
    pick['local_rank']=int(rank('R')<rank('B'))
    pick['evidence']=int(delta(m,j,a,'evidence',x,h)>=0)
    pick['plan']=default
    cols[k]=bank.open(k)
    terminal=options(q,cols,(0,1));shared=visual(q,cols,terminal,w,gw)
    opts=[activate(q,w,k,b) for b in [0,1]]
    ans={'second_only':[best(q,terminal,shared+o.apply(terminal))[0] for o in opts],
         'both':[final(q,terminal,shared,[u,o]) for o in opts]}
    return dict(first=ROLE[j],key=q['key'],source=SRC[a],temporary=pair(top),without_proposal=pair(neutral),
               peak=rnd(sig[0]),margin=rnd(sig[1]),zero_peak=rnd(s0[0]),zero_margin=rnd(s0[1]),
               **{name:rnd(value) for name,value in d.items()}),pick,ans
def main():
    w,gw,dev,gd,raw=prep();rs=rows('test')
    trials=[];detail=[]
    for rep in range(5):
        m,ex=training(dev,gd,raw,gw,rep)
        for j in (0,1):
            fitted=feature_drop(dev,gd,ex,gw,j)
            output=[play_shift(r,w,gw,m,fitted,j) for r in rs]
            trials.append((rep,j,output))
            if rep==0:detail.extend(d[0] for d in output)
    save('shift_inputs',detail)
    gold=labels('test',rs);results=[];decisive=[]
    for rep,j,seq in trials:
        for u in ['both','second_only']:
            predictions={k:[a[u][p[k]] for _,p,a in seq] for k in seq[0][1]}
            for m,values in predictions.items():
                z=summary(values,predictions['normal'],gold)
                results.append(dict(split=rep,first=ROLE[j],terminal=u,method=m,
                   route_changes=sum(p[m]!=p['normal'] for _,p,a in seq),**z))
                if rep==0 and m!='normal':
                    for r,(d,p,a),g,t,b in zip(rs,seq,gold,values,predictions['normal']):
                        if (t in g)==(b in g):continue
                        decisive.append(dict(first=ROLE[j],terminal=u,method=m,key=r['key'],
                           normal_action=SRC[p['normal']],new_action=SRC[p[m]],baseline=pair(b),new=pair(t),
                           normal_ok=int(b in g),new_ok=int(t in g)))
    save('shift_results',results);save('shift_changes',decisive)
    print('First-stage offsets preserved all within-question margins across 5 splits and both orders.')
if __name__=='__main__':main()
