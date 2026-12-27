"""Run from the extracted directory. All outputs are written in a temporary directory."""
import subprocess,sys,tempfile,shutil
from pathlib import Path
source=Path(__file__).resolve().parent
with tempfile.TemporaryDirectory() as tmp:
    work=Path(tmp)
    for f in source.iterdir():
        if f.suffix in ('.jsonl','.py','.sha256'):shutil.copyfile(f,work/f.name)
    for name in ('experiment','transfer','binding','identity','verify'):
        subprocess.run([sys.executable,str(work/(name+'.py'))],cwd=work,check=True)
    files={f.name for f in source.glob('*.csv')}
    assert files=={f.name for f in work.glob('*.csv')}
    assert (work/"weights.json").read_bytes()==(source/"weights.json").read_bytes()
    for f in sorted(files):
        assert (source/f).read_bytes()==(work/f).read_bytes(),f
    print('All',len(files),'tables reproduced byte for byte.')
