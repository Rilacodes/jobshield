import re
from pathlib import Path

from src import cats

ROOT = Path(__file__).resolve().parent.parent


def test_every_cat_the_code_uses_exists():
    code = "".join(p.read_text() for p in [*ROOT.glob("app_pages/*.py"), ROOT / "src" / "state.py"])
    names = set(re.findall(r'cats\.(?:show|waiting|blocked|first_time)\([^)]*?"([a-z_]+)"', code))
    names |= set(re.findall(r'cat="([a-z_]+)"', code))  # cats beside step taglines
    assert names, "no cats found in the code"
    missing = sorted(n for n in names if not cats.path(n).exists())
    assert not missing, f"missing images in assets/: {missing}"


def test_missing_cat_is_skipped_quietly():
    assert not cats.path("no_such_cat").exists()
    cats.show("no_such_cat")  # must not raise
