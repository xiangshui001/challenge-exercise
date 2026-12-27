"""Build an offline case browser from the tabular audit. Annotation data are display-only."""
from run import *
def build():
    rows=load('test');truth=load('test_gold')
    labels={q['key']:q for q in load('audit_only')}
    verify=[x for x in csv_read('decisions') if x['source']=='adapted' and x['mode']=='verify' and x['split']=='test' and x['proposal']=='raw']
    items=[]
    for r,c,g,v,a in zip(rows,load('test_boxes'),truth,verify,csv_read('expanded_cases'),strict=True):
        assert r['key']==g['key']==v['key']==a['key'] and c['id']==r['id']
        ann=labels[r['key']]
        parse=lambda t:list(map(int,t.split('-')))
        val=[parse(t) for t in [v['B'],v['R'],v['prelim'],v['chosen'],a['top5_base'],a['top5_shared']]]
        items.append(dict(key=r['key'],id=r['id'],words=r['names'],pred=r['predicates'][0],attr=r['attrs'],
                     gap=[round(r[k][1],5) for k in ('B','R')],role=v['asked'],vals=val,
                     ranks=r['ranks']['adapted'],boxes=np.round(np.asarray(c['boxes']),6).tolist(),
                     names=ann['names'],gold=g['gold'],ok=[int(p in g['gold']) for p in val]))
    template=(P/'viewer.template').read_text()
    out=template.replace('DATA_GOES_HERE',json.dumps(items,separators=(',',':')).replace('<','\\u003c'))
    (P/'GQA_320_Cases.html').write_text(out)
if __name__=='__main__':build()
