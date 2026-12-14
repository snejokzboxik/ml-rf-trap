"""Hash canonical Git blobs, independent of checkout line endings."""
import hashlib
from pathlib import Path
import subprocess
import sys

file = Path("MANIFEST.sha256")
entries = subprocess.check_output(["git","ls-files","-s","-z"]).split(b"\0")
lines = []
with subprocess.Popen(["git","cat-file","--batch"], stdin=subprocess.PIPE, stdout=subprocess.PIPE) as p:
    for entry in entries:
        if not entry:
            continue
        meta, name = entry.split(b"\t",1)
        if name == file.name.encode():
            continue
        oid = meta.split()[1]
        p.stdin.write(oid+b"\n")
        p.stdin.flush()
        header = p.stdout.readline().split()
        assert header[:2]==[oid,b"blob"]
        body = p.stdout.read(int(header[2]))
        assert p.stdout.read(1)==b"\n"
        assert hashlib.sha1(b"blob "+header[2]+b"\0"+body).hexdigest().encode()==oid
        lines.append(hashlib.sha256(body).hexdigest().encode()+b"  "+name+b"\n")
    p.stdin.close()
content = b"".join(lines)
if sys.argv[1:]==["--write"]:
    file.write_bytes(content)
else:
    subprocess.run(["git","diff","--quiet","--"],check=True)
    assert content == file.read_bytes().replace(b"\r\n",b"\n"), "Manifest differs from Git index"
print(len(lines),"Git blobs checked")
