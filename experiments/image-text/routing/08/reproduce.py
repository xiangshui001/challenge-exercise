"""Run from the extracted directory. All outputs are written in a temporary directory."""
import subprocess,sys,tempfile,shutil
from pathlib import Path
source=Path(__file__).resolve().parent
with tempfile.TemporaryDirectory() as tmp:
    work=Path(tmp)
    for f in source.iterdir():
        if f.suffix in ('.jsonl','.py','.sha256','.template'):shutil.copyfile(f,work/f.name)
    for name in ('run','revise','sources','joint','stability','verify','viewer'):
        subprocess.run([sys.executable,str(work/(name+'.py'))],cwd=work,check=True)
    assert (work/"GQA_Switch_320.html").read_bytes()==(source/"GQA_Switch_320.html").read_bytes()
    files={f.name for f in source.glob('*.csv')}
    assert files=={f.name for f in work.glob('*.csv')}
    for f in sorted(files):
        assert (source/f).read_bytes()==(work/f).read_bytes(),f
    print('All',len(files),'tables reproduced byte for byte.')
