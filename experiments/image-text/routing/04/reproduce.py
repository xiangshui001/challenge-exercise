"""Rerun the package in a temporary copy. Compare all distributed tables."""
from pathlib import Path
import shutil,tempfile,subprocess,sys
src=Path(__file__).resolve().parent
with tempfile.TemporaryDirectory() as tmp:
    work=Path(tmp)
    for f in src.iterdir():
        if f.suffix in ('.jsonl','.sha256','.py'):shutil.copyfile(f,work/f.name)
    for step in ['run.py','audit.py','verify.py']:
        subprocess.run([sys.executable,str(work/step)],cwd=work,check=True)
    files=sorted(t.name for t in work.glob('*.csv'))
    assert files==sorted(t.name for t in src.glob('*.csv'))
    for f in files:
        assert (src/f).read_bytes()==(work/f).read_bytes(),f
    print('All',len(files),'CSV files reproduced byte for byte.')
