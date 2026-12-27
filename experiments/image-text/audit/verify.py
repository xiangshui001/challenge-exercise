"""In-memory result checks. Add the original GPU-V2 zip to re-derive all GQA rows."""
from pathlib import Path
import csv,json,sys
from recheck_cpu import summarize as cpu_summary
import recheck_role as role, recheck_predictions as pred, recheck_oracles as oracle, recheck_candidates as scan
from recheck_oracles import P
def read(name):
    with (P/name).open() as f:
        return list(csv.DictReader(f))
def check(name,values):
    assert [{k:str(v) for k,v in x.items()} for x in values]==read(name),name
    print(name, 'ok',len(values))
def typed(name):
    def parse(k,v):
        if k in ['mode','task','split','group','path']: return v
        if k in ['sigma','budget','initial','even','fixed','feedback'] or k.startswith('uniform_'):return float(v)
        return int(v)
    return [{k:parse(k,v) for k,v in x.items()} for x in read(name)]
def main():
    cc=typed('cpu_rows.csv')
    check('cpu_summary.csv',cpu_summary(cc))
    refs={seed:json.loads((P/f'raw_{seed}.json').read_text()) for seed in [20261217,20261218]}
    assert len(cc)==3840
    for x in cc:
        ref=refs[x['seed']][x['idx']]
        k=f"{x['sigma']}_{x['path']}_{x['budget']}"
        assert ref[k]==x['feedback'] and ref[k+'_reads']==x['extra'] and ref[f"{x['sigma']}_initial"]==x['initial'] and int(ref['label'])==x['label']
    check('oracle_summary.csv',oracle.summarize(typed('oracle_rows.csv')))
    check('role_summary.csv',role.summarize(typed('role_rows.csv')))
    check('prediction_summary.csv',pred.summarize(typed('prediction_rows.csv')))
    if len(sys.argv)>1:
        src=Path(sys.argv[1])
        import zipfile
        with zipfile.ZipFile(src) as z:
            raw=z.read(next(t for t in z.namelist() if t.endswith('/manifests/test.json')))
        check('oracle_rows.csv',oracle.analyze(raw))
        check('role_rows.csv',role.make_rows(src))
        check('prediction_rows.csv',pred.extract(src))
        summary,examples=scan.scan(src)
        check('candidate_summary.csv',summary)
        assert json.loads(json.dumps(examples))==json.loads((P/'examples.json').read_text())
        print('examples.json ok')
if __name__=='__main__':main()
