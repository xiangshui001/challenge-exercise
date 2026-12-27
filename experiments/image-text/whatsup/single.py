"""Exploratory one-photo readout. No matching control photos for the target at prediction time."""
from audit import canonical, P, save, np
keys,ss=canonical()
subjects=np.asarray([x[0] for x in keys])
furn=np.asarray([x[1] for x in keys])
rows=[]
for name,s in ss.items():
    for axis,i in [('LR',0),('OU',2)]:
        j=i+1;a=(i+2)%4;b=a+1
        h=s[:,:,i]-s[:,:,j];y=h[:,[a,b]].mean(1)
        # For each target photo only its four scores are used. The features do not
        # change when the model's scores of the two competing captions are swapped.
        X=np.stack([s.mean(2),s[:,:,a]-s[:,:,b],(s[:,:,i]+s[:,:,j]-s[:,:,a]-s[:,:,b])/2],axis=2)[:,i:j+1,:]
        N=len(h)
        for variant in ['constant','scores','scores_furniture']:
            f=np.ones((*X.shape[:2],1))
            if variant!='constant':f=np.concatenate([f,X],2)
            if variant=='scores_furniture':
                for cat in ('table','chair'):
                    f=np.concatenate([f,np.repeat((furn==cat)[:,None,None],2,1)],2)
            pred=np.zeros((N,2))
            for test in sorted(set(subjects)):
                train=subjects!=test
                beta=np.linalg.lstsq(f[train].reshape(-1,f.shape[-1]),np.repeat(y[train],2),rcond=None)[0]
                pred[~train]=f[~train]@beta
            new=h[:,i:j+1]-pred
            correct=(new*np.array([1,-1]))>0
            rows.append(dict(model=name,axis=axis,variant=variant,photos=correct.sum(),pairs=correct.all(1).sum(),wrong_both=(~correct).all(1).sum(),rmse=np.sqrt(np.mean((y[:,None]-pred)**2))))
save('single_photo',rows)
