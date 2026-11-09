"""No credential may ever be committed: scan every tracked file for secret-shaped text."""
import pathlib, re, subprocess

ROOT = pathlib.Path(__file__).resolve().parents[1]
# Patterns are assembled from pieces so this file does not match itself.
SECRET_PATTERNS = [
    re.compile("SPOTIPY_CLIENT_" + r"SECRET=\s*[0-9a-fA-F]{8,}"),
    re.compile("refresh" + r"_token[\"']?\s*[:=]\s*[\"']?[A-Za-z0-9_\-]{16,}"),
    re.compile("BEGIN " + "PRIVATE KEY"),
]

def test_no_tracked_file_contains_a_secret():
    out = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True).stdout
    files = [ROOT / f for f in out.splitlines() if f]
    assert files, "git ls-files returned nothing"
    for p in files:
        if not p.is_file(): continue
        text = p.read_text(errors="ignore")
        for pat in SECRET_PATTERNS:
            assert not pat.search(text), f"{p.relative_to(ROOT)} matches {pat.pattern}"
