"""Verify every file in a clean source directory or GitHub/Zenodo ZIP against SHA256SUMS."""
import argparse
import hashlib
import zipfile
from pathlib import Path, PurePosixPath

MANIFEST="SHA256SUMS"
def digest(b):return hashlib.sha256(b).hexdigest()

def parse(payload):
    hashes={}
    for line in payload.decode("utf-8").splitlines():
        hexd,name=line.split("  ",1)
        p=PurePosixPath(name)
        if not (len(hexd)==64 and all(c in "0123456789abcdef" for c in hexd)
                and name and not p.is_absolute() and ".." not in p.parts and "\\" not in name
                and name not in hashes and name!=MANIFEST):
            raise ValueError(f"Invalid or duplicate manifest entry {name}")
        hashes[name]=hexd
    if not hashes:raise ValueError("Empty manifest")
    return hashes

def check_zip(path, expected_manifest=None):
    with zipfile.ZipFile(path) as z:
        files=[n for n in z.namelist() if not n.endswith("/")]
        assert len(files)==len(set(files))
        manifests=[n for n in files if PurePosixPath(n).name==MANIFEST]
        assert len(manifests)==1, manifests
        m=manifests[0];prefix=m[:-len(MANIFEST)];payload=z.read(m)
        if expected_manifest is not None:assert payload==expected_manifest
        hashes=parse(payload)
        if set(files)!={prefix+n for n in [*hashes,MANIFEST]}:raise ValueError("Archive membership differs")
        for name,hexd in hashes.items():
            if digest(z.read(prefix+name))!=hexd:raise ValueError(f"File mismatch: {name}")
    return hashes

def check_dir(path):
    hashes=parse((path/MANIFEST).read_bytes())
    for name,hexd in hashes.items():
        if digest((path/name).read_bytes())!=hexd:raise ValueError(f"File mismatch: {name}")
    return hashes

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path",nargs="?",type=Path,default=Path(__file__).resolve().parents[1])
    parser.add_argument("--against",type=Path,help="independent SHA256SUMS from the audited tag")
    args=parser.parse_args()
    hashes=check_dir(args.path) if args.path.is_dir() else check_zip(args.path,args.against.read_bytes() if args.against else None)
    print("Verified",len(hashes),"SHA-256 entries")
if __name__=="__main__":main()
