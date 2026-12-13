"""Execute only the CPU scripts in a fresh temporary directory."""
from pathlib import Path
import sys, tempfile, shutil, subprocess
src=Path(__file__).resolve().parent
with tempfile.TemporaryDirectory() as td:
    d=Path(td)
    for p in src.iterdir():
        if p.suffix in ('.py','.jsonl','.sha256'):
            shutil.copyfile(p,d/p.name)
    for p in ('replay.py','swap.py','check.py','umbrella.py'):
        subprocess.run([sys.executable,p],cwd=d,check=True)
    files=sorted(k.name for k in src.glob('*.csv'))
    assert files==sorted(k.name for k in d.glob('*.csv'))
    for k in files:
        assert (src/k).read_bytes()==(d/k).read_bytes(),k
    print(len(files),'tables identical.')
