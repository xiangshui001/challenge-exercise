"""End-to-end driver smoke with synthetic caches; not a performance experiment."""
import json, tempfile, subprocess, sys
from pathlib import Path
import torch
from train import PREDS,COLORS

def main():
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp); v1=root/'v1';v2=root/'v2';out=root/'run';out4=root/'run4';(v1/'data').mkdir(parents=True);(v2/'cache').mkdir(parents=True)
        torch.manual_seed(8)
        labels=['man','bag','chair'];(v1/'data'/'ontology.json').write_text(json.dumps(labels));torch.save(dict(categories=torch.randn(3,768),colors=torch.randn(len(COLORS),768),types=torch.randn(len(PREDS),2,768),masks=torch.ones(len(PREDS),2)),v1/'data'/'vocabulary.pt')
        for k,s in enumerate(['train','val','test']):
            rows=[]; boxes=[[.02,.02,.2,.2],[.35,.35,.5,.5],[.7,.7,.9,.9],[.75,.02,.9,.2]]
            for i in range(3):
                e=[[0,'left of',1],[1,'above',2]];rows.append(dict(id=f'{k}-{i}',pixel_sha256=f'{k}-{i}',names=['man','bag','chair','man'],attributes=[[],['red'],[],[]],boxes=boxes,all_edges=e,edges=e))
            (v1/'data'/f'{s}.json').write_text(json.dumps(rows));ids=[r['id'] for r in rows];torch.save(dict(ids=ids,patches=torch.randn(3,196,768)),v1/'data'/f'{s}_features.pt');torch.save(dict(ids=ids,crop=torch.randn(3,4,768),roi=torch.randn(3,4,768),boxes=torch.tensor([boxes]*3)),v2/'cache'/f'{s}.pt')
        common=['--v1',str(v1),'--v2',str(v2),'--out',str(out),'--device','cpu','--batch','2','--match-steps','2','--bind-steps','2','--read-steps','2','--revise-steps','3','--interval','1']
        for cmd in ('train','test'):subprocess.run([sys.executable,'train.py',cmd,*common],check=True)
        common4=['--v1',str(v1),'--v2',str(v2),'--run',str(out),'--out',str(out4),'--device','cpu','--seed','2109','--batch','2','--match-steps','2','--read-steps','2','--revise-steps','3','--interval','1']
        for cmd in ('train','test'):subprocess.run([sys.executable,'v4.py',cmd,*common4],check=True)
        subprocess.run([sys.executable,'verify_v4.py',str(out4)],check=True)
        assert (out4/'metrics.json').exists();assert (out4/'freeze.json').exists();print('V4 END TO END SMOKE PASS (synthetic features only)')
        assert (out/'metrics.json').exists();assert json.loads((out/'training.json').read_text())['revision_changed'];print('END TO END SMOKE PASS (synthetic features only)')
if __name__=='__main__':main()
