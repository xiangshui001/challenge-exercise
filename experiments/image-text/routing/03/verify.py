"""Leakage, equal-budget, numeric identity and reporting checks."""
from experts import *
from inspect_paths import table
from collections import Counter

HASHES={'dev':'07c4b15c716de637e070efd76ab580dfec563deae8305b338ccefdd6bf051e8f',
        'dev_gold':'ba60192cca113cb61f46f493343ed87742b71730d69f9e1a3b5ca75f6eecd820',
        'test':'d7e6ed41ee6c864edfefcce35086c0c82c56863d3dfdc4d9ad13eb1c441cc2d5',
        'test_gold':'c3d83b70f5c0bafbd31721d3fae7e37be74b22509f55495cd0796073608ed2d6'}
class Guard:
    """Expose exactly the requested two responses, and block every other action."""
    def __init__(self,r,route):
        self.r=r
        self.route=route
        self.log=''
    def __getitem__(self,k):
        if k in ('names','predicates','attrs','boxes','B'):return self.r[k]
        assert self.route[len(self.log):len(self.log)+1]==k
        self.log+=k
        return self.r[k]

def run():
    for stem,expected in HASHES.items():
        assert hashlib.sha256((P/(stem+'.jsonl')).read_bytes()).hexdigest()==expected
    trainrows=data('dev');rows=data('test')
    for r in trainrows+rows:
        assert set(r)=={'key','id','names','predicates','attrs','boxes','B','S','O','R'}
        assert len(r['S'])==len(r['O'])==len(r['boxes'])
        assert all(0<=k<=5 for k in r['S']+r['O'])
    gold=labels('dev',trainrows)
    feat=[list(blocks(r,g)) for r,g in zip(trainrows,gold)]
    w=fit_decoder(feat,np.arange(len(trainrows)))
    gates,y=train(trainrows,gold,feat,0)
    # Compressed and uncompressed conditional log likelihood must be identical.
    for r,g,features in zip(trainrows[::9],gold[::9],feat[::9]):
        from scipy.special import logsumexp
        for mask,(x,c,t) in zip(MASKS,features,strict=True):
            b=base(r);obs={k:r[k] for k in mask}
            s,o,code=encode(b,obs);z=design(b,obs,code)@w
            got=logsumexp(x@w+np.log(c))-t@(x@w)
            positive=[(a,b) in g for a,b in zip(s,o)]
            assert np.isclose(got,logsumexp(z)-z[positive].mean())
    print('Input integrity and conditional likelihood OK')
    traces=table('traces.csv')
    main={(t['key'],t['first']):t for t in traces if t['rep']=='0'}
    trial_count=0
    for r in rows:
        for first in ROLES:
            tr=main[r['key'],first]
            for method in ('pre','active'):
                route=tr[method+'_route']
                guard=Guard(r,route)
                actual,ans=play(guard,w,gates,method,first)
                assert actual==route==guard.log
                assert '-'.join(map(str,ans))==tr[method+'_answer']
                assert len(set(route))==2
                # Reconstruct the route without loading either second option.
                first_obs=r[first]
                summaries=init_features(base(r))
                if method=='active':
                    summaries=np.r_[summaries,feedback(base(r),first,first_obs)]
                logits=gates[first if method=='active' else 'pre'](summaries)
                assert choose(logits,first)==canon(route)
                trial_count+=1
    print(trial_count,'restricted replays OK, including independent route decisions without the two second options')
    ledger=table('replay.csv')
    gains=table('branches.csv')
    assert len(traces)==5*3*320 and len(ledger)==320
    for d in gains:
        subs=[t for t in traces if t['rep']==d['rep'] and t['first']==d['first']]
        assert len(subs)==320
        assert int(d['fix'])==sum(t['net']=='1' for t in subs)
        assert int(d['damage'])==sum(t['net']=='-1' for t in subs)
        assert int(d['changed_route'])==sum(int(t['changed_route']) for t in subs)
        assert int(d['changed_answer'])==sum(int(t['changed_answer']) for t in subs)
        assert int(d['changed_route'])==sum(int(d[k]) for k in ['equal_answer_swaps','still_wrong_swaps','still_right_swaps','fix','damage'])
    stats=table('summary.csv')
    support=table('support.csv')
    assert sum(s['support']=='solved_by_some_path' for s in support)==int(stats[0]['reachable_any'])
    assert all(int(q['reachable_any'])+int(q['unreachable'])==320 for q in stats)
    assert all(int(q['reachable_any'])==int(stats[0]['reachable_any'])+int(q['newly_reachable'])-int(q['lost']) for q in table('anchoring.csv'))
    assert Counter(q['rep'] for q in table('refit.csv') if q['chosen_on_dev']=='1')=={str(i):1 for i in range(5)}
    recovery=table('read_recovery.csv')
    for k in table('anchoring.csv'):
        group=[r for r in recovery if r['alpha']==k['B_weight']]
        assert len(group)==len({r['key'] for r in group})==int(k['absent_READ_cases'])
        assert sum(bool(int(r['ok_OR']) or int(r['ok_SR'])) for r in group)==int(k['restored_some_route'])
        assert sum(int(r['ok_active']) for r in group)==int(k['restored_active_S'])
    print('Trace accounting, branch reachability and development selection OK')
if __name__=='__main__':run()
