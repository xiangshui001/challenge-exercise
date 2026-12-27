"""Recalculate saved metrics; does not re-run inference."""
import argparse, json
from pathlib import Path
from v4 import summary
from train import truth_pairs,read,sha

def main(out):
    for p,h in read(out/'freeze.json').items():assert sha(p)==h,f'frozen file changed: {p}'
    metrics=read(out/'metrics.json')
    for split in ('val','test'):
        rows=read(out/f'{split}_rows.json');m=metrics[split]
        for k in ('singles','chains'):
            assert summary(rows[k])==m[k],f'{split}/{k}'
            for flag in ('duplicate','held'):
                sub=[r for r in rows[k] if r['query'][flag]]
                if sub:assert summary(sub)==m[k+'_'+flag]
        for d,r in rows['geometry'].items():assert truth_pairs(r['positive'],r['negative'])==m['geometry'][d]
    print('PASS: freeze hashes, natural binding, paired interventions, geometry metrics (MATCH aggregate not independently recomputed)')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('out',type=Path);main(p.parse_args().out)
