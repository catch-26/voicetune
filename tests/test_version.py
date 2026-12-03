import datetime
import os
import subprocess
import sys
import zipfile

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
import version  # noqa: E402


@pytest.fixture
def repo(tmp_path):
    def sh(*a):
        subprocess.run(["git", "-C", str(tmp_path), *a], check=True, capture_output=True)
    sh("init", "-q")
    (tmp_path / "run.sh").write_text("echo hi\n")
    (tmp_path / "run.sh").chmod(0o755)
    (tmp_path / "VERSION").write_text("old\n")
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests/t.py").write_text("x = 1\n")
    (tmp_path / ".gitattributes").write_text("/tests/** export-ignore\n/.gitattributes export-ignore\n")
    sh("add", "-A")
    return tmp_path


def test_content_id_ignores_version_and_export_ignore(repo):
    cid = version.content_id(str(repo))
    assert len(cid) == 5 and all(c in version.ALPHABET for c in cid)
    (repo / "VERSION").write_text("other\n")
    (repo / "tests/t.py").write_text("x = 2\n")
    assert version.content_id(str(repo)) == cid
    (repo / "run.sh").write_text("echo bye\n")
    assert version.content_id(str(repo)) != cid


@pytest.mark.parametrize("v,ok", [("2026.12.07", True), ("2026.12.07.2", True), ("2026.12.07.13", True), ("2026.12.07.1", False), ("2026.12.07.0", False), ("2026.02.30", False), ("2026.1.7", False), ("lx0jt", False), ("v2026.12.07", False)])
def test_valid(v, ok):
    assert version.valid(v) is ok


def test_next_version_counts_tags_of_the_day(repo):
    def tag(name):
        subprocess.run(["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t", "tag", "-a", "-m", name, name], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "x"], check=True)
    day = datetime.date(2026, 12, 7)
    assert version.next_version(str(repo), day) == "2026.12.07"
    tag("v2026.12.07")
    tag("v2026.12.06")
    assert version.next_version(str(repo), day) == "2026.12.07.2"
    tag("v2026.12.07.2")
    assert version.next_version(str(repo), day) == "2026.12.07.3"
    assert version.next_version(str(repo), datetime.date(2026, 12, 8)) == "2026.12.08"


def test_write_check_archive(repo, tmp_path_factory):
    with pytest.raises(SystemExit):
        version.main(["--root", str(repo), "--check"])
    version.main(["--root", str(repo), "--write", "--date", "2026-12-07"])
    assert (repo / "VERSION").read_text() == "2026.12.07\n"
    version.main(["--root", str(repo), "--check"])
    out = tmp_path_factory.mktemp("dist") / "a.zip"
    version.main(["--root", str(repo), "--archive", str(out)])
    with zipfile.ZipFile(out) as z:
        assert sorted(z.namelist()) == ["voicetune-2026.12.07/VERSION", "voicetune-2026.12.07/run.sh"]
        assert z.getinfo("voicetune-2026.12.07/run.sh").external_attr >> 16 & 0o111
        assert z.read("voicetune-2026.12.07/VERSION").decode() == "2026.12.07\n"


def test_repo_version_tool_runs():
    assert len(version.content_id(ROOT)) == 5
    assert version.valid(version.next_version(ROOT))
