"""Rebuild all outputs in an isolated copy. Compare with every distributed CSV."""
from pathlib import Path
import subprocess,sys,shutil,tempfile
p=Path(__file__).resolve().parent
with tempfile.TemporaryDirectory() as d:
    root=Path(d)
    for fn in [*p.glob('*.py'),*p.glob('*.jsonl')]:shutil.copyfile(fn,root/fn.name)
    for module in ['run.py','inspect_paths.py','diagnostics.py','verify.py']:
        subprocess.run([sys.executable,str(root/module)],cwd=root,check=True)
    files=sorted(x.name for x in root.glob('*.csv'))
    assert files==sorted(x.name for x in p.glob('*.csv'))
    for name in files:
        assert (p/name).read_bytes()==(root/name).read_bytes(),name
    print('All',len(files),'CSV output files reproduced byte for byte.')
