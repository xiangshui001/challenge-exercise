"""Original CPU-compatible GQA query construction excerpt from GPU V3 and V4."""
from itertools import product
COLORS=('black','blue','brown','gray','green','orange','pink','purple','red','white','yellow')
PREDS=sorted(set('left of|right of|above|below|under|on|behind|in front of|next to|near|holding|carrying|wearing|riding|looking at|eating|drinking|pulling|pushing|throwing|catching|feeding|walking on|sitting on|standing on'.split('|')))
HELD={('holding','on'),('wearing','near'),('riding','on'),('holding','left of'),('wearing','on')}
INV={'left of':'right of','right of':'left of','above':'below','below':'above'}

def color(r,i):
    c=set(r['attributes'][i])&set(COLORS);return next(iter(c)) if len(c)==1 else None

def make_query(r,edges):
    a,p,b=edges[0]; inds=[a,b]; preds=[p]
    if len(edges)==2:
        bb,pp,c=edges[1]; assert b==bb; inds.append(c);preds.append(pp)
    names=[r['names'][i] for i in inds]; attrs=[color(r,i) for i in inds]
    compatible=[[i for i,n in enumerate(r['names']) if n==name and (attr is None or color(r,i)==attr)] for name,attr in zip(names,attrs)]
    all_edges={tuple(e) for e in r['all_edges']}
    gold=[list(g) for g in product(*compatible) if len(set(g))==len(g) and all((i,p,j) in all_edges for i,p,j in zip(g,preds,g[1:]))]
    assert inds in gold
    return dict(names=names,attrs=attrs,preds=preds,gold=gold,compatible=compatible,reference=inds,held=tuple(preds) in HELD,duplicate=any(len(c)>1 for c in compatible))

