"""Competition rules that can be checked automatically (Analytics Cup 2.0)."""

import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
MAX_WORDS, MAX_FIGURES_AND_TABLES = 1000, 2


def readme_prose(text: str) -> str:
    """README text that counts as words: no code blocks, HTML comments, image or link targets."""
    text = re.sub(r"```.*?```", " ", text, flags=re.S)
    text = re.sub(r"<!--.*?-->", " ", text, flags=re.S)
    text = re.sub(r"!\[([^\]]*)\]\([^)]*\)", r"\1", text)   # image: keep alt text
    text = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", text)    # link: keep link text
    text = re.sub(r"<[^>]+>", " ", text)                     # inline html tags
    return text


def count_words(text: str) -> int:
    return len(re.findall(r"[A-Za-z0-9À-ÿ][\w'’.,%°/±×–-]*", readme_prose(text)))


def count_figures_and_tables(text: str) -> int:
    text = re.sub(r"```.*?```", " ", text, flags=re.S)
    images = len(re.findall(r"!\[[^\]]*\]\([^)]*\)", text)) + len(re.findall(r"<img\b", text, flags=re.I))
    tables = len(re.findall(r"(?m)^\|.*\|\s*\n\|\s*:?-{3,}", text))
    return images + tables


def test_word_counter():
    assert count_words("# Title\n\nTwo words. ```\ncode not counted\n``` ![alt text](x.png) [link](http://a)") == 6


def test_readme_within_limits():
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    assert count_words(text) <= MAX_WORDS
    assert count_figures_and_tables(text) <= MAX_FIGURES_AND_TABLES


def test_license_present():
    assert (ROOT / "LICENSE.md").is_file()


@pytest.mark.skipif(shutil.which("git") is None or not (ROOT / ".git").exists(), reason="not a git checkout")
def test_no_competition_data_tracked():
    files = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.split()
    banned = re.compile(r"\.(jsonl|parquet|zip|csv)$", re.I)
    assert [f for f in files if banned.search(f)] == []
