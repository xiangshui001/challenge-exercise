"""Build a self-contained, read-only case viewer with a terminal score slider."""
from engine import *
def main():
    w,gw,*_=prep();rs=rows('test');items=[]
    events=table('events')[:len(rs)];cases=table('cases')
    for r,k,e,c in zip(rs,table('joint_cases')[:len(rs)],events,cases,strict=True):
        assert r['key']==e['key']==k['key']==c['key'] and k['first']==e['first']=='S'
        q,col=view(r,3);pool=options(q,col,(0,1));base=visual(q,col,pool,w,gw)
        ps=[activate(q,w,j,SRC.index(source)) for j,source in enumerate(k['route'])]
        parts=[]
        for i,t in enumerate(pool):
            s,o=[f.match*int(t[f.role]==f.proposal[f.role]) for f in ps]
            joint=sum(f.joint*int(t==f.proposal) for f in ps)
            parts.append([pair(t),float(base[i]),float(s),float(o),float(joint)])
        parts.sort(key=lambda a:tuple(q['boxes'][int(z)] for z in a[0].split('-')))
        query=' '.join(z for z in [r['attrs'][0],c['subject'],c['relation'],r['attrs'][1],c['object']] if z)
        items.append(dict(id=r['id'],key=r['key'],query=query,boxes=[[round(v,7) for v in b] for b in r['boxes']],
                       B=c['B'],R=c['R'],gold=c['gold'].split('|'),step=e['intermediate'],plan=e['initial'],route=k['route'],
                       orig=k['original'],off=k['all'],rows=parts))
    js=json.dumps(items,separators=(',',':'),ensure_ascii=False).replace('</','<\\/')
    (P/'GQA_Switch_320.html').write_text((P/'viewer.template').read_text().replace('DATA_HERE',js))
if __name__=='__main__':main()
