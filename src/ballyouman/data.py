"""Download and locate the official SkillCorner open data used by ballyouman.

Only official sources are used (competition rule): the SkillCorner/opendata GitHub
repository, pinned to a fixed commit, and the SkillCorner/opendata-bodypose dataset on
Hugging Face, pinned to a fixed revision and verified by sha256.

Tracking files are stored with Git LFS: ``raw.githubusercontent.com`` serves a 133-byte
pointer, so they are fetched from ``media.githubusercontent.com`` instead.
"""

from __future__ import annotations

import hashlib
import http.client
import json
import os
import shutil
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

SKILLCORNER_REPO = "SkillCorner/opendata"
SKILLCORNER_COMMIT = "4340d274572876239c154c90bc507a9b3250a656"  # 2026-09-14, dynamic events v3
POSE_DATASET = "SkillCorner/opendata-bodypose"
POSE_REVISION = "a62e1ec1e3b82952042a7f7fa9dafd77c0e0822a"

MATCH_IDS: tuple[int, ...] = (
    1874553, 1886347, 1899585, 1925299, 1927964, 1953632, 1959846, 1986691, 1996435, 1996436,
    2006229, 2006363, 2007448, 2007721, 2010085, 2011166, 2013725, 2015213, 2016236, 2017461,
)
POSE_MATCH_IDS: tuple[int, ...] = (1925299, 1996435)
POSE_FILES: dict[int, tuple[int, str]] = {  # size_bytes, sha256 (from the dataset MANIFEST.json)
    1925299: (623_408_231, "0415665098d594fb5681815000f7a6312037788a3237910a9f41bb8de5c336a0"),
    1996435: (644_327_811, "64bcab2be9776172d062521d9a97e0e6f391fc9cacb331f9e42a6fe88cf8434b"),
}

_RAW = f"https://raw.githubusercontent.com/{SKILLCORNER_REPO}/{SKILLCORNER_COMMIT}/data/matches"
_LFS = f"https://media.githubusercontent.com/media/{SKILLCORNER_REPO}/{SKILLCORNER_COMMIT}/data/matches"
_HF = f"https://huggingface.co/datasets/{POSE_DATASET}/resolve/{POSE_REVISION}/raw"
_USER_AGENT = "ballyouman-data-downloader"


def default_data_dir() -> Path:
    """Data directory: ``$BALLYOUMAN_DATA`` if set, else a per-user cache directory.

    The default lives outside the repository (and outside synced folders such as OneDrive)
    because the full data set is several gigabytes.
    """
    env = os.environ.get("BALLYOUMAN_DATA")
    if env:
        return Path(env).expanduser()
    if sys.platform == "win32" and os.environ.get("LOCALAPPDATA"):
        return Path(os.environ["LOCALAPPDATA"]) / "ballyouman" / "data"
    return Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "ballyouman" / "data"


def match_dir(match_id: int, data_dir: Path | None = None) -> Path:
    return (data_dir or default_data_dir()) / "matches" / str(match_id)


def match_file(match_id: int, kind: str, data_dir: Path | None = None) -> Path:
    """Path of one match file; ``kind`` in {match, dynamic_events, phases_of_play, tracking}."""
    names = {
        "match": f"{match_id}_match.json",
        "dynamic_events": f"{match_id}_dynamic_events.csv",
        "phases_of_play": f"{match_id}_phases_of_play.csv",
        "tracking": f"{match_id}_tracking_extrapolated.jsonl",
    }
    if kind not in names:
        raise ValueError(f"unknown kind {kind!r}; expected one of {sorted(names)}")
    return match_dir(match_id, data_dir) / names[kind]


def pose_file(match_id: int, data_dir: Path | None = None) -> Path:
    if match_id not in POSE_FILES:
        raise ValueError(f"no body pose released for match {match_id}; available: {POSE_MATCH_IDS}")
    return (data_dir or default_data_dir()) / "pose" / f"{match_id}.jsonl.zip"


def _sha256(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def _expected_total(resp, offset: int) -> int | None:
    """Full file size announced by the server (Content-Range on a 206, else Content-Length)."""
    rng = resp.headers.get("Content-Range")  # "bytes 100-199/97091519"
    if rng and "/" in rng and not rng.endswith("/*"):
        return int(rng.rsplit("/", 1)[1])
    length = resp.headers.get("Content-Length")
    return offset + int(length) if length is not None else None


def _fetch(url: str, dest: Path, timeout: float = 120.0, retries: int = 8, backoff: float = 2.0) -> None:
    """Stream ``url`` to ``dest`` atomically (write ``.part`` then rename).

    Large downloads over slow links do get interrupted, so a dropped or stalled connection is
    retried with exponential backoff and resumed from the bytes already on disk (HTTP Range;
    both GitHub LFS and Hugging Face support it). The file is only renamed into place once its
    size matches what the server announced, so a silently truncated transfer is never accepted.
    """
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    last_error: Exception | None = None
    for attempt in range(retries + 1):
        if attempt:
            wait = min(backoff * 2 ** (attempt - 1), 60.0)
            print(f"  retry {attempt}/{retries} in {wait:.0f} s ({last_error})", flush=True)
            time.sleep(wait)
        offset = tmp.stat().st_size if tmp.is_file() else 0
        headers = {"User-Agent": _USER_AGENT}
        if offset:
            headers["Range"] = f"bytes={offset}-"
        req = urllib.request.Request(url, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                if offset and resp.status != 206:  # server ignored the range: start over
                    offset = 0
                total = _expected_total(resp, offset)
                with open(tmp, "ab" if offset else "wb") as out:
                    shutil.copyfileobj(resp, out, length=1 << 20)
        except urllib.error.HTTPError as e:
            if e.code == 416:  # range past the end: the partial file is stale, restart it
                tmp.unlink(missing_ok=True)
                last_error = e
                continue
            if e.code < 500 and e.code not in (408, 429):
                raise  # a wrong URL or a refusal will not fix itself
            last_error = e
            continue
        except (urllib.error.URLError, http.client.HTTPException, OSError) as e:  # timeouts, resets, short reads
            last_error = e
            continue
        size = tmp.stat().st_size
        if total is not None and size != total:
            last_error = ConnectionError(f"got {size} of {total} bytes")
            continue
        tmp.replace(dest)
        return
    raise RuntimeError(f"could not download {url} after {retries + 1} attempts: {last_error}. "
                       f"Run the same command again to resume from {tmp.name}.")


def _valid_match_file(path: Path, kind: str) -> bool:
    if not path.is_file() or path.stat().st_size == 0:
        return False
    with open(path, "rb") as fh:
        head = fh.read(4096)
    if head.startswith(b"version https://git-lfs"):
        return False  # LFS pointer instead of data
    if kind == "tracking":
        first = head.split(b"\n", 1)[0]
        try:
            return "frame" in json.loads(first) and path.stat().st_size > 1_000_000
        except ValueError:
            return False
    if kind == "match":
        try:
            with open(path, encoding="utf-8") as fh:
                return "players" in json.load(fh)
        except ValueError:
            return False
    return b"," in head.split(b"\n", 1)[0]  # csv header


def download_match(match_id: int, data_dir: Path | None = None, tracking: bool = True,
                   verbose: bool = True) -> dict[str, Path]:
    """Download (if missing or invalid) the files of one match. Returns ``{kind: path}``."""
    if match_id not in MATCH_IDS:
        raise ValueError(f"match {match_id} is not part of the SkillCorner open data")
    kinds = ["match", "dynamic_events", "phases_of_play"] + (["tracking"] if tracking else [])
    out = {}
    for kind in kinds:
        path = match_file(match_id, kind, data_dir)
        if not _valid_match_file(path, kind):
            base = _LFS if kind == "tracking" else _RAW
            if verbose:
                print(f"downloading {path.name}", flush=True)
            _fetch(f"{base}/{match_id}/{path.name}", path)
            if not _valid_match_file(path, kind):
                raise RuntimeError(f"downloaded {path} but its content is invalid (LFS pointer or truncated)")
        out[kind] = path
    return out


def download_pose(match_id: int, data_dir: Path | None = None, verbose: bool = True) -> Path:
    """Download (if missing or corrupt) one body-pose zip and verify size and sha256."""
    path = pose_file(match_id, data_dir)
    size, sha = POSE_FILES[match_id]
    if path.is_file() and path.stat().st_size == size and _sha256(path) == sha:
        return path
    if verbose:
        print(f"downloading pose {path.name} (~{size / 1e6:.0f} MB)", flush=True)
    _fetch(f"{_HF}/{match_id}.jsonl.zip", path)
    if path.stat().st_size != size or _sha256(path) != sha:
        path.unlink(missing_ok=True)
        raise RuntimeError(f"pose file for match {match_id} failed the size/sha256 check")
    return path


def download_all(data_dir: Path | None = None, tracking: bool = True, pose: bool = False,
                 match_ids: tuple[int, ...] = MATCH_IDS, verbose: bool = True) -> None:
    for mid in match_ids:
        download_match(mid, data_dir, tracking=tracking, verbose=verbose)
    if pose:
        for mid in POSE_MATCH_IDS:
            if mid in match_ids:
                download_pose(mid, data_dir, verbose=verbose)
