"""Print the talk example. The joint column is a marginal, not a truth probability."""
from replay import read, np, rank_score, fit_ranks, G, csv, P

def main():
    tr, dv, ts = map(read, ('tr', 'dv', 'ts'))
    beta = fit_ranks(dv)
    _, predictor = G.fit(tr)
    row = next(t for t in ts if t['id']=='2409472')
    n = len(row['boxes'])
    a, c = np.indices((n,n))
    features = G.geom(row['boxes'],a.ravel(),c.ravel()).reshape(n,n,-1)
    u,p,w = [rank_score(row['top5'], key, beta) for key in ('woman','umbrella','man')]
    f,g = [np.exp(features @ predictor(r)) for r in ('holding','above')]
    np.fill_diagonal(f,0.)
    np.fill_diagonal(g,0.)
    L, R = u @ f, g @ w
    distributions = [p, p*L, p*R, p*L*R]
    assert [v.argmax() for v in distributions[1:]]==[4,18,4]
    for name,vec in zip(['prior','left','right','joint'],distributions):
        normalized = vec/vec.sum()
        print(f'{name:>7}   box 4 = {normalized[4]:.5f}   box 18 = {normalized[18]:.5f}   other boxes = {1-normalized[4]-normalized[18]:.5f}')
    ratio = (p*L) @ R / ((p@L)*(p@R))
    with open(P/'predictions.csv') as f:
        pred = next(t for t in csv.DictReader(f) if (t['key'],t['signal'],t['head'])==('575','crop','specific'))
    assert pred['image']==row['id'] and abs(float(pred['log_ratio'])-np.log(ratio))<1e-8
    print(f'shared/split = {ratio:.5f}   accept = {ratio>1}')
if __name__=='__main__':
    main()
