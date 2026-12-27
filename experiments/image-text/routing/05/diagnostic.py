"""Use labels only after freezing predictions, to diagnose available answers."""
from run import *
from collections import Counter
from itertools import product
def diagnose():
    d,pred=compute()
    assert hashlib.sha256((P/'audit_only.jsonl').read_bytes()).hexdigest()==(P/'audit_input.sha256').read_text().split()[0]
    annotations={q['key']:q for q in load('audit_only')}
    ledger=[];coverage=[];counts=[];oracles=[];ranked=[]
    for s in ('test','chain'):
        data=d[s];gds=labels(s,data)
        pv=pred[s,'adapted','raw','verify']
        aggregate={}
        for q,g,t in zip(data,gds,pv,strict=True):
            lab=annotations[q['key']]
            a,b=t.left,t.right;n=len(a)
            roles_valid=[{z[k] for z in g} for k in range(n)]
            def nouns(z):return [lab['names'][j]==q['names'][k] for k,j in enumerate(z)]
            def attrs(z):return [attr is None or attr==lab['colors'][j] for j,attr in zip(z,q['attrs'],strict=True)]
            def instance(z):return [j in roles_valid[k] for k,j in enumerate(z)]
            def failure(z):
                if z in g:return 'correct'
                if not all(nouns(z)):return 'name_mismatch'
                if not all(attrs(z)):return 'color_mismatch'
                if not all(instance(z)):return 'same_class_wrong_instance'
                return 'crossed_valid_roles'
            assert all(failure(x)=='correct' and all(nouns(x)) and all(attrs(x)) for x in g)
            same=a==b
            miss=a not in g and b not in g
            tag='agree' if same else 'disagree'
            row=dict(split=s,key=q['key'],image=q['id'],group=tag,neither=int(miss),B=pretty(a),R=pretty(b),
                     gold='|'.join(pretty(x) for x in sorted(g)),B_failure=failure(a),R_failure=failure(b),
                     preliminary_failure=failure(t.preliminary),verified_failure=failure(t.selected),
                     B_classes='|'.join(lab['names'][i] for i in a),R_classes='|'.join(lab['names'][i] for i in b),
                     checked=t.letters(),correct_before=int(t.preliminary in g),correct_after=int(t.selected in g))
            for j,fn in [('class',nouns),('class_color',lambda z:[a and b for a,b in zip(nouns(z),attrs(z))]),('role',instance)]:
                for subset in ['first','all']:
                    ks=[k for k,_,_ in t.log] if subset=='first' else list(range(n))
                    left=sum(fn(a)[k] for k in ks);right=sum(fn(b)[k] for k in ks)
                    chosen=a if left>right else b if right>left else t.preliminary
                    row[j+'_'+subset]=int(chosen in g)
            row['pair_oracle']=int(not miss)
            row['reachable_checked_only']=int(any(all(gold[k]==t.preliminary[k] for k in range(n) if k not in [z[0] for z in t.log]) for gold in g))
            row['nearest_edits']=min(sum(i!=j for i,j in zip(x,z)) for x in (a,b) for z in g)
            row['variants_old']=len({a,b})
            # Include original bindings and all legal recombinations of role pools.
            for k in [0,1,3,5]:
                pools=[{a[j],b[j]}|{i for i,tier in enumerate(q['ranks']['adapted'][j]) if 0<tier<=k} for j in range(n)]
                cand={v for v in product(*pools) if len(set(v))==n}
                assert a in cand and b in cand
                row['num_'+str(k)]=len(cand);row['hit_'+str(k)]=int(bool(cand&g))
            if t.log:
                j,u,v=t.log[0];other=[i for i in range(n) if i!=j]
                row['both_lack_class']=int(not nouns(a)[j] and not nouns(b)[j])
                row['unchanged_wrong']=int(all(a[k]==b[k] for k in other) and not row['reachable_checked_only'])
                row['has_correct_named_endpoint']=int(nouns(t.selected)[j])
            else:
                row.update(both_lack_class='',unchanged_wrong='',has_correct_named_endpoint='')
            ledger.append(row)
        L=[r for r in ledger if r['split']==s]
        for group,items in [('all',L),('both_wrong',[r for r in L if r['neither']])]+[(k,[r for r in L if r['group']==k]) for k in ['agree','disagree']]:
            for version in ['preliminary_failure','verified_failure']:
                cc=Counter(r[version] for r in items)
                counts.append(dict(split=s,group=group,version=version,n=len(items),**{key:cc[key] for key in
                    ('correct','name_mismatch','color_mismatch','same_class_wrong_instance','crossed_valid_roles')}))
            oracles.append(dict(split=s,group=group,n=len(items),**{key:sum(r[key] for r in items) for key in
                               ('correct_before','correct_after','class_first','class_color_first','role_first',
                                'class_all','class_color_all','role_all','pair_oracle','reachable_checked_only')},
                                need_one=sum(r['nearest_edits']==1 for r in items),need_many=sum(r['nearest_edits']>1 for r in items)))
            for k in ['old',0,1,3,5]:
                nums=[r['variants_old' if k=='old' else 'num_'+str(k)] for r in items]
                hits=sum(r['pair_oracle' if k=='old' else 'hit_'+str(k)] for r in items)
                coverage.append(dict(split=s,group=group,k=k,n=len(items),oracle=hits,mean_options=round(np.mean(nums),4),median_options=np.median(nums),max_options=max(nums)))
    save('failure_ledger',ledger);save('failure_counts',counts);save('oracle',oracles);save('coverage',coverage)
    for name,k in [('failure_counts',9),('oracle',5),('coverage',6)]:
        print(*((P/(name+'.csv')).read_text().splitlines()[:k]),sep='\n')
if __name__=='__main__':diagnose()
