"""Check public results offline, using the standard library only."""
import ast
import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def read_csv(name):
    with (ROOT / name).open(encoding='utf-8', newline='') as source:
        return list(csv.DictReader(source))


def check(name, value, expected):
    if value != expected:
        raise ValueError(f'{name} got {value}, expected {expected}')
    print(name, value)


def main():
    for line in (ROOT / 'SHA256SUMS').read_text().splitlines():
        digest, name = line.split('  ', 1)
        if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != digest:
            raise ValueError(name)
    for src in ROOT.rglob('*.py'):
        ast.parse(src.read_bytes(), filename=str(src))
    ranks = read_csv('course/01_retrieval/positive-ranks.csv')
    for axis, target in [('t2i', [5000, 4602, 4910]), ('i2t', [1000, 988, 999])]:
        rows = [r for r in ranks if r['direction'] == axis]
        check(axis, [len(rows)] + [sum(min(map(int, r[m].split())) <= 10 for r in rows)
                                    for m in ['B0', 'B1']], target)
    vsr = read_csv('course/spatial-scores.csv')
    for axis, target in [('LR', [200, 109, 151, 69, 27]), ('UD', [123, 62, 87, 46, 21])]:
        pairs = [[(float(r[k+'_score']) > 0) == bool(int(r['label'])) for k in ('global','local')]
                 for r in vsr if r['axis'] == axis]
        check(axis, [len(pairs), *map(sum, zip(*pairs)), pairs.count([False,True]),
                     pairs.count([True,False])], target)
    sim = [r for p in sorted((ROOT/'synthetic/v4').glob('raw*.json'))
           for r in json.loads(p.read_bytes())]
    for noise, expected in [('0.28',[366,421,452,445,471]), ('0.36',[304,318,345,356,408])]:
        check(noise, [sum((r[noise+'_'+k] >= 3/512) == r['label'] for r in sim)
                      for k in ('initial','repeat_0.5','cross_0.5','repeat_2.0','cross_2.0')], expected)
    routes = read_csv('routing/10/anonymous.csv')
    def success(r, method):
        return int(r[r[method]+'_good'])
    for r in routes:
        if success(r,'route') != int(r['correct']):
            raise ValueError(r['key'])
    pairs = [(success(r,'direct'),success(r,'route')) for r in routes]
    check('controller', [len(set(r['key'] for r in routes)), *map(sum,zip(*pairs)),
                         pairs.count((0,1)), pairs.count((1,0)),
                         sum(max(int(r['B_good']),int(r['R_good'])) for r in routes)],
          [320,133,129,1,5,140])
    for row in read_csv('sceneprop/legacy_summary.csv'):
        if row['group']=='all':
            check(row['method'],[int(row[k]) for k in ('n','independent','joint','fix','harm')],
                  {'BIND':[99,7,20,13,0], 'READ':[99,4,13,9,0]}[row['method']])
    print('PASS')


if __name__ == '__main__':
    main()
