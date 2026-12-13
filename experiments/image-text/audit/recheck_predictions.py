"""Evaluate archived V2 independent-edge predictions on the original 51 and the augmented 99."""
from recheck_oracles import P, save, SHA, sets, sys, json, hashlib, zipfile, csv
HASH={'BIND':'36e2f1ab67f5101ccd8cca9435f0af98308da5a6c28c30a4c33fd8efa8325b7d','READ':'2449fe2e624e60259d5c6f516e568c4b427563dcf3285fdba3e1484b4c867db8'}
def extract(src):
    rows=[]
    with zipfile.ZipFile(src) as z:
        def grab(path,h):
            b=z.read(next(t for t in z.namelist() if t.endswith('/'+path)))
            assert hashlib.sha256(b).hexdigest()==h
            return json.loads(b)
        docs={r['id']:(i,r) for i,r in enumerate(grab('manifests/test.json',SHA))}
        for k,h in HASH.items():
            pred=grab('run/test_'+k+'_chain.json',h)
            assert len(pred)==len({x['id'] for x in pred})==99
            for x in pred:
                i,r=docs[x['id']]
                q,E,R,G=sets(r,r['edges'])
                assert set(map(tuple,x['gold']))==G and q['attrs']==x['attrs'] and q['names']==x['names']
                assert x['success']==(tuple(x['prediction']) in G)
                left,right=x['isolated_pairs']
                u,v=left[1],right[0]
                C=q['compatible'][1]
                rows.append(dict(mode=k,idx=i,primary=int(not x['enrichment']),conflict=int(u!=v),same_pair=int(left==right),single_middle=int(len(C)==1),names_ok=sum(r['names'][a]==q['names'][1] for a in [u,v]),compatible=sum(a in C for a in [u,v]),left_valid=int(tuple(left) in sets(r,r['edges'][:1])[-1]),right_valid=int(tuple(right) in sets(r,r['edges'][1:])[-1]),joined_success=int(x['success'])))
    return rows
def summarize(rows):
    out=[]
    for k in ['BIND','READ']:
        for split in ['main','all']:
            sel=[r for r in rows if r['mode']==k and (r['primary'] or split=='all')]
            assert len(sel)==(51 if split=='main' else 99)
            c=[r for r in sel if r['conflict']]
            out.append(dict(model=k,split=split,n=len(sel),joined_total=sum(x['joined_success'] for x in sel),conflicts=len(c),name_only_both=sum(x['names_ok']==2 for x in c),both_match=sum(x['compatible']==2 for x in c),one_matches=sum(x['compatible']==1 for x in c),neither_matches=sum(x['compatible']==0 for x in c),both_local_valid=sum(x['left_valid']*x['right_valid'] for x in c),single_middle=sum(x['single_middle'] for x in c),same_pair=sum(x['same_pair'] for x in c),joined_success_on_conflicts=sum(x['joined_success'] for x in c)))
    return out
if __name__=='__main__':
    if len(sys.argv)>1:
        data=extract(sys.argv[1]);save('prediction_rows.csv',data)
    else:
        with (P/'prediction_rows.csv').open() as f:data=[{k:v if k=='mode' else int(v) for k,v in r.items()} for r in csv.DictReader(f)]
    save('prediction_summary.csv',summarize(data));print((P/'prediction_summary.csv').read_text())
