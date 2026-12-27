"""Exhaustive scan of annotated edges in the existing manifests, no new negatives."""
from collections import Counter,defaultdict
from recheck_oracles import P,save,json,zipfile,sys,hashlib,itertools,sets
from query_rules import color, HELD
from recheck_role import DIGESTS
def scan(source):
    summary=[]; examples=[]
    for split,h in DIGESTS.items():
        with zipfile.ZipFile(source) as z:
            raw=z.read(next(x for x in z.namelist() if x.endswith('/manifests/'+split+'.json')))
        assert hashlib.sha256(raw).hexdigest()==h
        docs=json.loads(raw)
        count=Counter()
        for idx,r in enumerate(docs):
            edges=r['all_edges']
            # Keep the old task restrictions. Remove the cap, deduplicate by visible query within image.
            seen=set()
            for a in edges:
                for b in edges:
                    if a[2]!=b[0] or a[0]==b[2] or a[1]==b[1]:continue
                    if split!='test' and (a[1],b[1]) in HELD:continue
                    q,E,R,G=sets(r,[a,b])
                    key=tuple(q['names']+q['attrs']+q['preds'])
                    if key in seen:continue
                    seen.add(key)
                    left={v for u,v in sets(r,[a])[-1]}
                    right={u for u,v in sets(r,[b])[-1]}
                    both={v for u,v,w in G}
                    count['distinct']+=1
                    count['locally_competing']+=bool((left|right)-both)
                    count['both_shrink_by_intersection']+=bool(left-right and right-left)
                    count['two_ambiguous_one_joint']+=len(left)>1 and len(right)>1 and len(both)==1
            # Two outgoing facts with a shared subject. Require distinct object categories
            # so the match is forced by intersection rather than object inequality.
            desc=lambda i:(r['names'][i],color(r,i))
            support=defaultdict(set)
            for u,p,v in edges:
                if u!=v:support[desc(u),p,desc(v)].add(u)
            for ka,kb in itertools.combinations(support,2):
                if ka[0]!=kb[0] or ka[2][0]==kb[2][0]:continue
                A,B=support[ka],support[kb]
                if len(A&B)!=1 or not A-B or not B-A:continue
                count['shared_subject_examples']+=1
                examples.append(dict(split=split,idx=idx,scene_id=r['id'],subject=ka[0],p=ka[1],object1=ka[2],q=kb[1],object2=kb[2],subjects1=sorted(A),subjects2=sorted(B),shared=sorted(A&B)))
        summary.append(dict(split=split,**{k:count[k] for k in ['distinct','locally_competing','both_shrink_by_intersection','two_ambiguous_one_joint','shared_subject_examples']}))
    return summary,examples
if __name__=='__main__':
    if len(sys.argv)!=2:raise SystemExit('Pass the original GPU-V2-20261209.zip for full scan.')
    summary,examples=scan(sys.argv[1])
    save('candidate_summary.csv',summary)
    (P/'examples.json').write_text(json.dumps(examples,indent=2,ensure_ascii=False)+'\n')
    print(summary, examples)
