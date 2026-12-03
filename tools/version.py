"""Release version and archive.

A release is named by its date in Europe/Vienna, YYYY.MM.DD, with .2, .3, ...
for further releases on the same day. The tag is v<version> and VERSION holds
<version>. Releases before 2026-12-03 have no tag; lx0jt (2026-12-03) used a
content hash as its name.

The content id is 5 characters [a-z0-9] derived from a hash of every tracked
file that ships in the release archive: files marked export-ignore in
.gitattributes and VERSION itself are left out. Same files give the same id.

  python3 tools/version.py                  print the next version for today
  python3 tools/version.py --write          write the next version to VERSION
  python3 tools/version.py --check          fail when VERSION is not YYYY.MM.DD[.n]
  python3 tools/version.py --id             print the content id
  python3 tools/version.py --archive out.zip   zip the shipped files under voicetune-<VERSION>/
"""
import argparse
import datetime
import hashlib
import os
import re
import subprocess
import sys
import zipfile
import zoneinfo

ALPHABET = "0123456789abcdefghijklmnopqrstuvwxyz"
PATTERN = re.compile(r"(\d{4})\.(\d{2})\.(\d{2})(?:\.([2-9]|[1-9]\d+))?")


def git(root, *args, stdin=None):
    return subprocess.run(["git", "-C", root, *args], input=stdin, capture_output=True, check=True).stdout


def shipped(root):
    files = [f for f in git(root, "ls-files", "-z").decode().split("\0") if f]
    files = [f for f in files if os.path.isfile(os.path.join(root, f))]
    attrs = git(root, "check-attr", "-z", "--stdin", "export-ignore", stdin="\0".join(files).encode()).decode().split("\0")
    ignored = {attrs[i] for i in range(0, len(attrs) - 2, 3) if attrs[i + 2] == "set"}
    return sorted(f for f in files if f not in ignored)


def content_id(root):
    lines = "".join(
        f"{hashlib.sha256(open(os.path.join(root, f), 'rb').read()).hexdigest()}  ./{f}\n"
        for f in shipped(root) if f != "VERSION"
    )
    n = int(hashlib.sha256(lines.encode()).hexdigest(), 16)
    return "".join(ALPHABET[n // 36 ** i % 36] for i in range(5))


def valid(v):
    m = PATTERN.fullmatch(v)
    if not m:
        return False
    try:
        datetime.date(*map(int, m.groups()[:3]))
    except ValueError:
        return False
    return True


def next_version(root, day=None):
    day = day or datetime.datetime.now(zoneinfo.ZoneInfo("Europe/Vienna")).date()
    base = day.strftime("%Y.%m.%d")
    taken = set(git(root, "tag", "-l", f"v{base}*").decode().split())
    try:
        remote = git(root, "ls-remote", "--tags", "origin", f"refs/tags/v{base}*").decode().split()
        taken |= {r.removeprefix("refs/tags/") for r in remote if r.startswith("refs/tags/")}
    except subprocess.CalledProcessError:
        pass
    if f"v{base}" not in taken:
        return base
    n = 2
    while f"v{base}.{n}" in taken:
        n += 1
    return f"{base}.{n}"


def archive(root, out, name):
    prefix = f"voicetune-{name}/"
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for f in shipped(root):
            path = os.path.join(root, f)
            info = zipfile.ZipInfo(prefix + f, date_time=(1980, 1, 1, 0, 0, 0))
            info.external_attr = (0o100755 if os.access(path, os.X_OK) else 0o100644) << 16
            info.compress_type = zipfile.ZIP_DEFLATED
            z.writestr(info, open(path, "rb").read())


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--root", default=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    p.add_argument("--date", type=datetime.date.fromisoformat)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--write", action="store_true")
    g.add_argument("--check", action="store_true")
    g.add_argument("--id", action="store_true")
    g.add_argument("--archive")
    a = p.parse_args(argv)
    vfile = os.path.join(a.root, "VERSION")
    have = open(vfile).read().strip() if os.path.exists(vfile) else ""
    if a.id:
        print(content_id(a.root))
    elif a.check:
        if not valid(have):
            sys.exit(f"VERSION is {have!r}, expected YYYY.MM.DD or YYYY.MM.DD.n (n >= 2): run python3 tools/version.py --write")
        print(have)
    elif a.archive:
        archive(a.root, a.archive, have)
        print(have)
    else:
        v = next_version(a.root, a.date)
        if a.write:
            open(vfile, "w").write(v + "\n")
        print(v)


if __name__ == "__main__":
    main()
