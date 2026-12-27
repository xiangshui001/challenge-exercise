"""Recompute from packed inputs in a temporary copy. Compare every table and the case viewer."""
from pathlib import Path
import sys,subprocess,tempfile,shutil
p=Path(__file__).resolve().parent
with tempfile.TemporaryDirectory() as temp:
    dest=Path(temp)
    for f in p.iterdir():
        if f.suffix in ('.sha256','.py','.template','.jsonl','.cjs'):
            shutil.copyfile(f,dest/f.name)
    for name in ['run','diagnostic','position','ablate','verify','export_viewer']:
        subprocess.run([sys.executable,str(dest/(name+'.py'))],cwd=dest,check=True)
    old={f.name for f in p.glob('*.csv')}
    assert old=={f.name for f in dest.glob('*.csv')}
    for name in sorted(old|{'GQA_320_Cases.html'}):
        assert (p/name).read_bytes()==(dest/name).read_bytes(),name
    print('Reproduced all',len(old),'CSV files and HTML byte-for-byte.')
    if shutil.which('node'):subprocess.run(['node','viewertest.cjs'],cwd=dest,check=True)
