"""Post hoc controls on proposal composition, the older BIND gate, and visual source changes."""
from engine import *
from itertools import product
TYPES={'A':'adapted','N':'native','P':'roi'}
def direct(r):
    return tuple((r[a][0][0],r[b][0][1]) for a,b in PATHS)
def old(r,w,g,kill):
    v=w.copy()
    if kill=='B':v[:6]=0
    elif kill=='R':v[6:12]=0
    return score(*view(r,3),3,v,g).choice
def main():
    w,gw,dev,gd,raw=prep();rs=rows('test');origin=data('test')
    assert [r['key'] for r in rs]==[r['key'] for r in origin]
    tr={}
    for u,v in product(TYPES,repeat=2):
        changed=[dict(r,cols=[o['ranks'][TYPES[u]][0],o['ranks'][TYPES[v]][1]]) for r,o in zip(rs,origin)]
        tr[u+v]=[potential(r,w,gw) for r in changed]
    ablation={k:[old(r,w,gw,k) for r in rs] for k in ['keep','R','B']}
    old_b=np.array([r['R'][1]>r['B'][1] for r in rs])
    aa=tr['AA']
    assert all(t.answers[3]==q for t,q in zip(aa,ablation['B']))
    changed=np.array([t.answers[0]!=q for t,q in zip(aa,ablation['R'])])
    assert np.all(~changed|old_b)
    g=labels('test',rs)
    tables=[];cross=[];legacy=[];versions=[]
    for name,rset,gs in [('dev',dev,gd),('test',rs,g)]:
        direct_out=[direct(r) for r in rset]
        y=np.array([[p in valid for p in q] for q,valid in zip(direct_out,gs)])
        only=~y[:,[0,3]].any(1)&y[:,[1,2]].any(1)
        cross.append(dict(split=name,n=len(gs),**{k:int(y[:,j].sum()) for j,k in enumerate(PATHS)},
                any_pure=y[:,[0,3]].any(1).sum(),only_mixed=only.sum(),keys='|'.join(r['key'] for r,b in zip(rset,only) if b)))
    orig_y=judge(aa,g)
    for name,ts in tr.items():
        y=judge(ts,g)
        pure=y[:,[0,3]].any(1);added=y.any(1)&~pure
        novel=np.array([[t.answers[k] not in (t.answers[0],t.answers[3]) for k in [1,2]] for t in ts])
        tables.append(dict(source=name,covered=sum(any(p in valid for p in t.final_pool) for t,valid in zip(ts,g)),
               **{k:int(y[:,j].sum()) for j,k in enumerate(PATHS)},pure=pure.sum(),any_path=y.any(1).sum(),
               only_mixed=added.sum(),keys='|'.join(r['key'] for r,b in zip(rs,added) if b),novel_answers=novel.any(1).sum(),
               novel_correct=(novel&y[:,1:3]).any(1).sum(),all_same=sum(len(set(t.answers))==1 for t in ts),
               correctness_moves=(y.any(1)&~y.all(1)).sum()))
    for i,(r,t) in enumerate(zip(rs,aa)):
        legacy.append(dict(key=r['key'],old_B_suppressed=int(old_b[i]),old_BB_diff=int(changed[i]),
                old=pair(ablation['keep'][i]),old_no_R=pair(ablation['R'][i]),old_no_B=pair(ablation['B'][i]),
                BB=pair(t.answers[0]),RR=pair(t.answers[3]),raw_BR=pair(direct(r)[1]),raw_RB=pair(direct(r)[2])))
    prev=np.array([p in valid for p,valid in zip(ablation['R'],g)])
    for k,preds in [(k,np.array([p in valid for p,valid in zip(c,g)])) for k,c in ablation.items()]+[('pure_BB',orig_y[:,0]),('pure_RR',orig_y[:,3])]:
        versions.append(dict(method=k,**compare(preds,prev)))
    assert [q['right'] for q in versions]==[122,114,125,116,125]
    save('visual_sources',tables);save('raw_cross',cross);save('legacy_cases',legacy);save('old_rule',versions)
    print('Checked old gate and all nine visual source combinations.')
if __name__=='__main__':main()
