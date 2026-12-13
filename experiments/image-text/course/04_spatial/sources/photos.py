"""Read individual public SWiG photos by ZIP member, verifying archive identity and CRC."""
import concurrent.futures
import io
import json
import struct
import sys
import urllib.request
import zipfile
import zlib
from pathlib import Path
from public_meta import ARCHIVE,HERE,fetch

SIZE=13593232136
ETAG='"eac848bee9e2c2a056f2442a2f805241-811"'
def chunk(start,end):
    raw,headers=fetch(ARCHIVE,{"Range":f"bytes={start}-{end}","If-Match":ETAG},timeout=45)
    fields={k.lower():v for k,v in headers.items()}
    assert fields["content-range"]==f"bytes {start}-{end}/{SIZE}" and fields["etag"]==ETAG
    return raw

class Archive(io.RawIOBase):
    def __init__(self):self.pos=0
    def seek(self,offset,whence=0):
        self.pos=offset+(0,self.pos,SIZE)[whence];return self.pos
    def tell(self):return self.pos
    def read(self,n=-1):
        if n<0:n=SIZE-self.pos
        end=min(self.pos+n,SIZE)
        if end<=self.pos:return b""
        data=chunk(self.pos,end-1);self.pos=end;return data
    def seekable(self):return True

def download(names):
    names=sorted(set(names))
    idx=HERE/"archive-index.json"
    if not idx.exists():
        with zipfile.ZipFile(Archive()) as archive:
            table={Path(z.filename).name:[z.header_offset,z.compress_size,z.compress_type,z.CRC,z.file_size] for z in archive.infolist()
                   if not z.is_dir() and "__MACOSX" not in z.filename and not Path(z.filename).name.startswith(".")}
        idx.write_text(json.dumps(table,separators=(",",":")))
    table=json.loads(idx.read_bytes());folder=HERE/"photos";folder.mkdir(exist_ok=True)
    def one(name):
        offset,compressed,method,crc,size=table[name]
        dst=folder/name
        if dst.is_file():
            assert zlib.crc32(dst.read_bytes())==crc;return
        raw=chunk(offset,min(SIZE-1,offset+compressed+511))
        assert raw[:4]==b"PK\x03\x04"
        name_len,extra_len=struct.unpack_from("<HH",raw,26);start=30+name_len+extra_len
        assert Path(raw[30:30+name_len].decode()).name==name
        payload=raw[start:start+compressed]
        if len(payload)!=compressed:payload=chunk(offset+start,offset+start+compressed-1)
        image=zlib.decompress(payload,-15) if method==8 else payload
        assert method in (0,8) and len(image)==size and zlib.crc32(image)==crc
        dst.write_bytes(image)
    with concurrent.futures.ThreadPoolExecutor(max_workers=14) as pool:
        for i,_ in enumerate(pool.map(one,names),1):
            if i%60==0:print("Photos verified",i,flush=True)
    print("Complete",len(names),flush=True)

if __name__=="__main__":
    data=json.loads((HERE/(sys.argv[1]+".json")).read_bytes())
    download(r["f"] for r in data)
