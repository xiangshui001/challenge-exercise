"""Independent check by zeroing coefficient slices before recomputing each masked score."""
from run import *
def main():
    rs=rows('test');w,gw,ms,_=train();f=before(rs,gw,ms)['first']
    states0=outcomes(rs,w,gw,f)
    gd=labels('test',rs)
    gate=table('gate_cases')
    rows0=table('fixed_masks')
    records=table('mask_cases')
    n=len(rs)
    yy=np.zeros((n,31),bool)
    strict=np.zeros_like(yy)
    chosen=np.zeros((n,2),bool)
    names='BRSOG'
    for i,(r,ss,g) in enumerate(zip(rs,states0,gd)):
        q,cols=view(r,3)
        pool=ss[3].pool
        good=np.array([z in g for z in pool])
        a,b=displayed(r)
        cd=np.array([int(x==a[0])+2*int(y==a[1])+4*int(x==b[0])+8*int(y==b[1])+16*cols[0][x]+96*cols[1][y] for x,y in pool])
        design=E.design(q,{'R':q['R']},cd)
        geometry=G.geom(r['boxes'],*np.array(pool).T)
        winners={}
        for j,row in enumerate(rows0):
            z=w.copy();a1=row['active']
            if r['R'][1]>r['B'][1]:z[:6]=0
            for c,sl in zip(names[:4],[slice(6),slice(6,12),slice(12,15),slice(15,18)]):
                if c not in a1:z[sl]=0
            v=design@z
            if 'G' in a1:v+=geometry@gw
            best=min(range(len(pool)),key=lambda k:(-v[k],tuple(q['boxes'][pool[k][0]]),tuple(q['boxes'][pool[k][1]]),k))
            yy[i,j]=good[best]
            strict[i,j]=v[good].max(initial=-np.inf)>v[~good].max(initial=-np.inf)+1.e-9
            if j<6:winners['keep' if j==0 else row['disabled']]=pool[best]
        assert winners['keep']==ss[3].choice
        for j,(policy,field) in enumerate([('gate','final'),('only_B','only_B_final')]):
            pred=winners[gate[i][policy]]
            assert pair(pred)==gate[i][field]
            chosen[i,j]=pred in g
        assert int(records[i]['any_strict'])==strict[i].any()
        assert int(records[i]['one_off_strict'])==strict[i,1:6].any()
    for j,row in enumerate(rows0):
        assert yy[:,j].sum()==int(row['score'])
        assert strict[:,j].sum()==int(row['strict_total'])
    for j,log in enumerate(table('gate_results')[:2]):
        report=compare(chosen[:,j],yy[:,0])
        for k,val in report.items():assert np.isclose(float(log[k]),val)
    print('Verified all 9,920 masked readouts, and 640 learned outputs from individual coefficient blocks.')
if __name__=='__main__':main()
