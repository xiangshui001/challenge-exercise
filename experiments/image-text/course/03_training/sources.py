"""Pin official Flickr30K Entities annotation archives; photographs stay on the server."""
import hashlib
import json
import urllib.request
from pathlib import Path

root=Path(__file__).resolve().parent
repo="BryanPlummer/flickr30k_entities"
def fetch(url):
    request=urllib.request.Request(url,headers={"User-Agent":"Flickr30K-research-experiment"})
    with urllib.request.urlopen(request,timeout=120) as response:
        return response.read()
rev="68b3d6f12d1d710f96233f6bd2b6de799d6f4e5b"
metadata={"repo":repo,"revision":rev,"files":{}}
for name in ("annotations.zip","UNRELATED_CAPTIONS"):
    blob=json.loads(fetch(f"https://api.github.com/repos/{repo}/contents/{name}?ref={rev}"))
    data=fetch(f"https://raw.githubusercontent.com/{repo}/{rev}/{name}")
    assert hashlib.sha1(f"blob {len(data)}\0".encode()+data).hexdigest()==blob["sha"]
    (root/name).write_bytes(data)
    metadata["files"][name]=hashlib.sha256(data).hexdigest()
(root/"source.json").write_text(json.dumps(metadata,indent=2))
print(metadata)
