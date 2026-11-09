# tests/test_public_copy.py
"""scripts/public_copy.py: a one-commit snapshot that is refused if any private string would go with it."""
import importlib.util, pathlib, subprocess
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("public_copy", ROOT / "scripts" / "public_copy.py")
pc = importlib.util.module_from_spec(spec); spec.loader.exec_module(pc)

def test_scan_reports_category_length_and_line_never_the_string():
    files = {"a.md": "intro\nWe played Zebrafog Nights loud\n", "b.py": "x = 1\n"}
    hits = pc.scan(files, [("playlist_name", "zebrafog nights"), ("track_title", "Not Here At All")], allow=set())
    assert hits == [("playlist_name", 15, "a.md", 2)]

def test_allowlisted_strings_are_skipped_by_hash():
    files = {"a.md": "late drive home\n"}
    assert pc.scan(files, [("vibe_text", "late drive home")], allow={pc.digest("Late Drive Home")}) == []

def test_needles_cover_names_titles_ids_vibes_and_skip_short_ones(tmp_data, tmp_path, monkeypatch):
    from models import FakeSpotify, Track
    from library import refresh
    from ledger import Ledger
    monkeypatch.setattr(pc, "secrets", lambda: ["s3cr3t-value-1234"])
    sp = FakeSpotify()
    t = Track("spotify:track:4uLU6hMCjMI75M1A2tKUQC", "A Long Song Title", [("a", "A")], "al", 2020, 1, 1)
    sp.catalog[t.uri] = t; sp.liked.append((t, "2024-01-01T00:00:00Z"))
    sp.add_playlist("Zebrafog Nights", [(t, "x")]); sp.add_playlist("Aux", [(t, "x")])
    refresh(sp, ig_dir=tmp_path); Ledger().enqueue("imessage", "rainy walk", imessage_rowid=1)
    got = set(pc.needles(tmp_data))
    assert {("playlist_name", "Zebrafog Nights"), ("track_title", "A Long Song Title"), ("vibe_text", "rainy walk"),
            ("spotify_id", "4uLU6hMCjMI75M1A2tKUQC"), ("secret", "s3cr3t-value-1234")} <= got
    assert ("playlist_name", "Aux") not in got

def test_export_leaves_out_working_docs_and_the_generated_plist():
    files = pc.export()
    assert "vibes.py" in files and "docs/writeup.md" in files and "scripts/eval_on_ac.sh" in files
    assert not [p for p in files if p.startswith(("docs/superpowers/", "launchd/"))]
    assert files["scripts/eval_on_ac.sh"][1] & 0o111                     # stays executable

def test_main_refuses_when_a_private_string_would_be_published(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(pc, "export", lambda: {"a.md": (b"Zebrafog Nights\n", 0o644)})
    monkeypatch.setattr(pc, "needles", lambda data: [("playlist_name", "Zebrafog Nights")])
    monkeypatch.setattr(pc, "load_allow", lambda: set())
    dest = tmp_path / "out"
    assert pc.main([str(dest)]) == 1 and not dest.exists()
    out = capsys.readouterr().out
    assert "BLOCK playlist_name" in out and "a.md:1" in out and "Zebrafog" not in out

def test_main_writes_one_commit_with_no_remote_when_clean(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(pc, "export", lambda: {"a.md": (b"hello\n", 0o644), "s/run.sh": (b"#!/bin/sh\n", 0o755),
                                               "c.png": (b"\x89PNG\r\n\x1a\n\x00\xff", 0o644)})
    monkeypatch.setattr(pc, "needles", lambda data: [("playlist_name", "Zebrafog Nights")])
    monkeypatch.setattr(pc, "load_allow", lambda: set())
    dest = tmp_path / "out"
    assert pc.main([str(dest)]) == 0
    git = lambda *a: subprocess.run(["git", "-C", str(dest), *a], capture_output=True, text=True).stdout.strip()
    assert git("rev-list", "--count", "HEAD") == "1" and git("remote") == ""
    assert sorted(git("ls-files").split()) == ["a.md", "c.png", "s/run.sh"] and (dest / "s/run.sh").stat().st_mode & 0o111
    assert "1 binary" in capsys.readouterr().out

def test_main_will_not_write_into_a_folder_that_has_files(tmp_path, monkeypatch):
    dest = tmp_path / "out"; dest.mkdir(); (dest / "x").write_text("x")
    assert pc.main([str(dest)]) == 2

def test_main_email_flag_sets_the_commit_author_email(tmp_path, monkeypatch):
    monkeypatch.setattr(pc, "export", lambda: {"a.md": (b"hello\n", 0o644)})
    monkeypatch.setattr(pc, "needles", lambda data: [])
    monkeypatch.setattr(pc, "load_allow", lambda: set())
    dest = tmp_path / "out"
    assert pc.main([str(dest), "--email", "1+someone@users.noreply.github.com"]) == 0
    log = subprocess.run(["git", "-C", str(dest), "log", "-1", "--format=%ae %ce"], capture_output=True, text=True).stdout.split()
    assert log == ["1+someone@users.noreply.github.com"] * 2
