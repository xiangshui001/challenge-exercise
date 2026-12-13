"""Recompute primary actions with restricted views and verify all score identities."""
from run import *
from diagnostic import diagnose
import position
from collections import Counter

class Bank:
    """The chosen role is allowed once. No unqueried role or non-proposed box is visible."""
    def __init__(self,row,source):
        a,b=row['B'][0],row['R'][0]
        self.allowed=next((k for k in range(len(a)) if a[k]!=b[k]),None)
        self.history=[]
        self.ret=None
        if self.allowed is not None:
            j=self.allowed;self.expect=(j,a[j],b[j])
            col=row['ranks'][source][j]
            self.ret=(col[a[j]],col[b[j]])
    def inspect(self,k,i,j,expand=False):
        assert not expand and self.ret is not None and not self.history and self.expect==(k,i,j)
        self.history.append((k,*self.ret))
        return (*self.ret,None)
def verify():
    d,p=compute()
    n=0
    for s,rows in d.items():
        for src in SOURCES:
            for r,t in zip(rows,p[s,src,'raw','verify'],strict=True):
                data={k:r[k] for k in ('B','R')}
                bank=Bank(r,src)
                assert run(data,src,'verify',bank)==t
                used=r['R'][1]>r['B'][1]
                if bank.ret:
                    a,b=[z if z!=0 else 6 for z in bank.ret]
                    if a!=b:used=b<a
                assert t.selected==tuple(r['R' if used else 'B'][0])
                n+=1
    print('Restricted reads and independent decisions:',n)
    for r in csv_read('summary'):
        number=lambda k:int(r[k])
        assert number('correct')-number('baseline')==number('fix')-number('harm')==number('net')
        assert number('changed')==number('fix')+number('harm')+number('neutral')
        if not r['mode'].startswith('search'):assert number('third_proposal')==0
        if r['mode']=='ignore':assert not number('changed')
        if r['split']=='test' and r['source']=='adapted' and r['mode']=='ignore':
            assert number('correct')=={'raw':98,'SR':102,'OR':100}[r['proposal']]
    q=csv_read('failure_ledger')
    for t in q:
        assert int(t['pair_oracle'])<=int(t['hit_0'])<=int(t['hit_1'])<=int(t['hit_3'])<=int(t['hit_5'])
        assert int(t['correct_after'])<=int(t['pair_oracle'])
        assert int(t['correct_after'])==int(t['verified_failure']=='correct')
    by={r['key']:r for r in q}
    # A separate two-stage check. Decide on reopening before providing the second full role column.
    raw=d['test'];G=labels('test',raw)
    beta=position.frozen_weights()
    w,lookup=position.fit(load('geometry_train'))
    expanded=csv_read('expanded_cases')
    triggered=0;current=0;total=0;calls=0
    for r,box,z,g in zip(raw,load('test_boxes'),expanded,G,strict=True):
        a=r['B'][0];b=r['R'][0]
        j=1 if a[0]==b[0] and a[1]!=b[1] else 0
        sparse=[None,None];sparse[j]=r['ranks']['adapted'][j]
        visible=dict(B=r['B'],R=r['R'],ranks={'adapted':sparse})
        first,k,again=position.trigger(visible)
        calls+=2
        assert k==j and pretty(first)==z['first'] and int(again)==int(z['reopen'])
        current+=first in g
        if again:
            calls+=1
            triggered+=1
            sparse[1-j]=r['ranks']['adapted'][1-j]
            visible['predicates']=r['predicates']
            opts,_=position.score_pool(visible,box['boxes'],beta,w,lookup)
            assert all(pretty(pair)==z[u+'_'+v] for (u,v),pair in opts.items())
            first=opts['top5','shared']
        total+=first in g
        assert z['key']==r['key'] and by[r['key']]['image']==r['id']
        assert set(box)=={'id','boxes'}
    row=next(x for x in csv_read('reopen') if x['source']=='shared' and x['rule']=='suspect')
    assert total==int(row['correct']) and triggered==int(row['reopen']) and current==100
    print('Streaming trigger, correct and number of read slots:',triggered,total,calls)
    stats={(x['pool'],x['source']):x for x in csv_read('position')}
    for (k,v),stat in stats.items():
        col=k+'_'+v
        assert int(stat['correct'])==sum(int(x['ok_'+col]) for x in expanded)
        if k=='two':assert int(stat['open_answers'])==0
        if k=='top5':
            solved=sum(int(x['ok_'+col]) for x in expanded if by[x['key']]['neither']=='1')
            assert solved<=int(stat['open_right'])
    assert len(csv_read('overrides'))==31
    print('Input hashes, candidate bounds, triggered reads, position and score accounting passed.')
if __name__=='__main__':verify()
