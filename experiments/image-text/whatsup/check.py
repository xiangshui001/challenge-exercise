"""Independent arithmetic checks and descriptive uncertainty by subject name."""
import numpy as np
import csv,sys
from audit import canonical,save,P
from derive import export
keys,ss=canonical()
if len(sys.argv)>1:
    rows,train=export(sys.argv[1])
    for f,vals in [('scores.csv',rows),('training_counts.csv',[train])]:
        with (P/f).open() as file: assert [{k:str(v) for k,v in item.items()} for item in vals]==list(csv.DictReader(file))
subjects=sorted(set(x[0] for x in keys))
assert len(subjects)==58
rng=np.random.default_rng(8815)
resamples=rng.multinomial(len(subjects),np.repeat(1/len(subjects),len(subjects)),size=10000)
ix=np.array([subjects.index(k[0]) for k in keys])
weights=resamples[:,ix]
mass=weights.sum(1)
rows=[]; placebo=[]
for k,scores in ss.items():
    n4=sum(np.all(np.delete(r[i],i)<r[i,i]) for r in scores for i in range(4))
    assert n4==dict(BIND=110,READ=108)[k]
    for tag,i in [('LR',0),('OU',2)]:
        j=i+1; a=(i+2)%4; b=a+1
        diag=scores[:,i,i]+scores[:,j,j]
        off=scores[:,i,j]+scores[:,j,i]
        contrast=diag-off
        pos=diag>off
        assert np.all(diag!=off)
        dl=scores[:,i,i]-scores[:,i,j];dr=scores[:,j,j]-scores[:,j,i]
        offset=(scores[:,a,i]+scores[:,b,i]-scores[:,a,j]-scores[:,b,j])/2
        adj=(dl>offset)&(dr>-offset)
        raw=(dl>0)&(dr>0)
        gain=adj.astype(int)-raw
        assert np.array_equal(pos,dl+dr>0)
        assert (pos.sum(),raw.sum(),adj.sum())=={('BIND','LR'):(99,7,49),('READ','LR'):(93,5,29),('BIND','OU'):(57,0,25),('READ','OU'):(57,4,18)}[k,tag]
        assert not np.any(raw&(scores[:,i,i]>scores[:,j,i])&(scores[:,j,j]>scores[:,i,j]))
        for metric,x in [('relative',pos),('raw',raw),('adjusted',adj),('net_gain',gain)]:
            lo,hi=np.quantile((weights@x.astype(float))/mass,[.025,.975])
            rows.append(dict(model=k,axis=tag,metric=metric,estimate=x.mean(),lo=lo,hi=hi))
        other=scores[:,i,a]+scores[:,j,b]-scores[:,i,b]-scores[:,j,a]
        placebo.append(dict(model=k,photo_axis=tag,matched_positive=pos.sum(),swapped_text_axis_positive=(other>0).sum(),swapped_tie=(other==0).sum(),matched_median=np.median(contrast),swapped_median=np.median(other),positive_gt_1e_3=(contrast>.001).sum()))
save('bootstrap',rows);save('axis_control',placebo)
print('4-way, strict, independent margins and group counts agree. Cases:',len(keys),'subject names:',len(subjects))
