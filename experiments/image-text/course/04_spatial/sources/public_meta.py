"""Download pinned public metadata, and inspect the original photo archive index."""
import hashlib
import http.client
import json
import urllib.request
from pathlib import Path
import time

HERE=Path(__file__).resolve().parent
ARCHIVE="https://swig-data-weights.s3.us-east-2.amazonaws.com/images_512.zip"
def fetch(url,headers=None,timeout=60):
    req=urllib.request.Request(url,headers={"User-Agent":"paired-vision-course-research",**(headers or {})})
    for attempt in range(6):
        try:
            with urllib.request.urlopen(req,timeout=timeout) as r:return r.read(),dict(r.headers)
        except (OSError,http.client.HTTPException):
            if attempt==5:raise
            time.sleep(1+attempt)
def gh(repo,branch,names):
    rev=json.loads(fetch(f"https://api.github.com/repos/{repo}/commits/{branch}")[0])["sha"]
    tree=json.loads(fetch(f"https://api.github.com/repos/{repo}/git/trees/{rev}?recursive=1")[0])["tree"]
    found={}
    for short,fn in names.items():
        item=next(x for x in tree if fn(x["path"]))
        path=HERE/(short+".json")
        raw=path.read_bytes() if path.is_file() else b""
        if hashlib.sha1(f"blob {len(raw)}\0".encode()+raw).hexdigest()!=item["sha"]:
            raw=fetch(f"https://raw.githubusercontent.com/{repo}/{rev}/{item['path']}",timeout=150)[0]
        assert hashlib.sha1(f"blob {len(raw)}\0".encode()+raw).hexdigest()==item["sha"]
        (HERE/(short+".json")).write_bytes(raw);found[short]={"path":item["path"],"sha256":hashlib.sha256(raw).hexdigest()}
    return {"repo":repo,"rev":rev,"files":found}
if __name__=="__main__":
    valse=gh("Heidelberg-NLP/VALSE","main",{"valse":lambda s:"actant" in s.lower() and s.endswith(".json")})
    print(valse,flush=True)
    swig=gh("allenai/swig","master",{k:lambda s,k=k:s.lower()==f"swig_jsons/{k}.json" for k in ("train","dev","imsitu_space")})
    print(swig,flush=True)
    (HERE/"public-source.json").write_text(json.dumps([valse,swig],indent=2))
    req=urllib.request.Request(ARCHIVE,method="HEAD")
    with urllib.request.urlopen(req,timeout=30) as response:
        print("archive",response.status,response.headers.get("Content-Length"),response.headers.get("ETag"),flush=True)
