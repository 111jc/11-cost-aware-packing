"""Seal the staged publication files, or package the exact tagged source tree."""
import argparse
import subprocess
from pathlib import Path

from verify_release import MANIFEST, check_dir, check_zip, digest

ROOT = Path(__file__).resolve().parents[1]

def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT)

def seal():
    staged = {name for name in git("ls-files", "-z").decode("utf-8").split("\0") if name}
    paths = sorted(staged - {MANIFEST})
    if not paths:
        raise ValueError("Stage the reviewed publication files before sealing")
    subprocess.run(["git", "diff", "--exit-code", "--", *paths], cwd=ROOT, check=True)
    manifest = "".join(f"{digest((ROOT/name).read_bytes())}  {name}\n" for name in paths)
    (ROOT/MANIFEST).write_text(manifest, encoding="utf-8", newline="\n")
    print("Sealed", len(check_dir(ROOT)), "publication files")

def package(tag):
    sha = git("rev-parse", "--verify", f"refs/tags/{tag}^{{commit}}").decode().strip()
    directory = ROOT/"release"
    directory.mkdir(exist_ok=True)
    name = f"11-cost-aware-packing-{tag}"
    target = directory/(name+".zip")
    subprocess.run(["git", "archive", "--format=zip", f"--prefix={name}/",
                    f"--output={target}", sha], cwd=ROOT, check=True)
    sealed = git("show", f"{sha}:{MANIFEST}")
    count = len(check_zip(target, sealed))
    (directory/f"{name}.sha256").write_text(
        f"{digest(target.read_bytes())}  {target.name}\n", encoding="ascii", newline="\n")
    print(tag, sha, count, "files verified", target.name)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", help="package this audited version tag")
    args = parser.parse_args()
    if args.tag is None:
        seal()
    else:
        package(args.tag)

if __name__ == "__main__":
    main()
