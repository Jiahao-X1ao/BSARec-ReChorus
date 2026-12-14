"""Validate Grocery, prepare official MovieLens-1M, or create a deterministic toy set."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import ssl
import subprocess
import sys
from types import SimpleNamespace
import urllib.error
import urllib.parse
import urllib.request
import zipfile

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
from helpers.CourseSeqReader import CourseSeqReader  # noqa: E402

UPSTREAM_COMMIT = "c164ec4303cc20ddcfbd1b57de366a481811d1e5"
MOVIELENS_URL = "https://files.grouplens.org/datasets/movielens/ml-1m.zip"
GROCERY_NAME = "Grocery_and_Gourmet_Food"
GROCERY_SHA256 = {
    "train": "75847958fbcfec35dd0a20bda43432c22a5d7e5b5fe571fef0b25ff580b475f4",
    "dev": "39a17a018a883991cce4404a0e9d38bc7f1fda09fb8fafabd3b3e5811fdb9c80",
    "test": "3e0ac1cf6acc4e4a96964e7334a0a2f592097197ad36f25dc6b336154f834aa4",
}
# Git's autocrlf checkout preserves data values but changes byte hashes on Windows.
# Only the two known byte representations are accepted; arbitrary changes fail.
GROCERY_CRLF_SHA256 = {
    "train": "026610b38a04930b84468cd6a7407ec9de52393d42eff910d9783856f21adaa6",
    "dev": "524aeba840c7170281902406f394071bb8d4d8ffc4185d80ed7d1bc3ab03de32",
    "test": "9d5591a373a17575f2988f5b5951fa5027fb695c53ce0f857f9497168db51f20",
}
MOVIELENS_NAME = "MovieLens_1M"
TOY_NAME = "Toy"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_json(path: Path, document: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(document, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(path)


class HTTPSOnlyRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, request, response, code, message, headers, new_url):
        if urllib.parse.urlsplit(new_url).scheme.lower() != "https":
            raise urllib.error.URLError("Refusing a non-HTTPS download redirect")
        return super().redirect_request(request, response, code, message, headers, new_url)


def download_https(url: str, temporary: Path) -> None:
    """Download into a caller-owned temporary file with TLS checks enabled."""
    if urllib.parse.urlsplit(url).scheme.lower() != "https":
        raise ValueError("Dataset downloads require HTTPS")
    request = urllib.request.Request(url, headers={"User-Agent": "ReChorus-Course-Reproduction/1.0"})
    print(f"Downloading {url}", flush=True)
    try:
        opener = urllib.request.build_opener(HTTPSOnlyRedirectHandler())
        with opener.open(request, timeout=60) as response, temporary.open("wb") as output:
            while chunk := response.read(1024 * 1024):
                output.write(chunk)
    except urllib.error.URLError as exc:
        # Some Windows Python CA stores are incomplete. System curl can use
        # OS certificates, still verifying TLS and allowing HTTPS redirects only.
        curl = shutil.which("curl")
        if not isinstance(exc.reason, ssl.SSLCertVerificationError) or not curl:
            raise
        print("Python certificate store failed; retrying with system curl certificate verification.", flush=True)
        subprocess.run([curl, "--fail", "--location", "--silent", "--show-error",
                        "--proto", "=https", "--proto-redir", "=https", "--max-time", "180",
                        "--output", str(temporary), url], check=True)


def check_grocery_hash(path: Path, phase: str, allow_crlf_checkout: bool = False) -> None:
    actual = sha256_file(path)
    accepted = {GROCERY_SHA256[phase]}
    if allow_crlf_checkout:
        accepted.add(GROCERY_CRLF_SHA256[phase])
    if actual not in accepted:
        raise ValueError(f"Grocery {phase} SHA-256 mismatch: expected {GROCERY_SHA256[phase]}, got {actual}. "
                         "Existing source files are never overwritten; keep custom data under a different dataset name.")


def validate_dataset(data_dir: Path, dataset: str, metadata: dict | None = None) -> dict:
    corpus = CourseSeqReader(SimpleNamespace(path=str(data_dir), dataset=dataset, sep="\t"))
    folder = data_dir / dataset
    train_items = set(corpus.data_df["train"].item_id)
    train_users = set(corpus.data_df["train"].user_id)
    statistics = {}
    for phase, stats in corpus.split_statistics.items():
        frame = corpus.data_df[phase]
        statistics[phase] = dict(stats)
        statistics[phase].update({
            "min_timestamp": float(frame.time.min()),
            "max_timestamp": float(frame.time.max()),
            "items_not_in_train": len(set(frame.item_id) - train_items),
            "users_not_in_train": len(set(frame.user_id) - train_users),
        })
    lengths = np.array([len(history) for history in corpus.user_his.values()])
    document = {
        "schema_version": 1,
        "dataset": dataset,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "upstream_rechorus_commit": UPSTREAM_COMMIT,
        "metadata": metadata or {},
        "users": len(corpus.user_his),
        "items": corpus.n_items - 1,
        "interactions": len(corpus.all_df),
        "sequence_length": {"min": int(lengths.min()), "median": float(np.median(lengths)),
                            "mean": float(lengths.mean()), "max": int(lengths.max())},
        "splits": statistics,
        "files": {phase + ".csv": {"sha256": sha256_file(folder / (phase + ".csv")),
                                    "bytes": (folder / (phase + ".csv")).stat().st_size}
                  for phase in ("train", "dev", "test")},
        "ordering": "timestamp, split priority train/dev/test, original row order; unique event positions",
        "candidate_filter": "Only events preceding the target; retain target even if repeated; exclude padding 0",
        "evaluation": "full item catalog, no sampled negatives",
    }
    atomic_json(folder / "manifest.json", document)
    return document


def prepare_grocery(data_dir: Path) -> dict:
    folder = data_dir / GROCERY_NAME
    folder.mkdir(parents=True, exist_ok=True)
    # Check all existing sources before making any downloads. A mismatch does
    # not trigger a repair that could overwrite a user's modified data.
    for phase in ("train", "dev", "test"):
        target = folder / (phase + ".csv")
        if target.exists():
            if not target.is_file():
                raise ValueError(f"Expected a regular source file: {target}")
            check_grocery_hash(target, phase, allow_crlf_checkout=True)
    for phase in ("train", "dev", "test"):
        target = folder / (phase + ".csv")
        if not target.exists():
            temporary = target.with_suffix(".csv.part")
            url = f"https://raw.githubusercontent.com/THUwangcy/ReChorus/{UPSTREAM_COMMIT}/data/{GROCERY_NAME}/{phase}.csv"
            try:
                download_https(url, temporary)
                check_grocery_hash(temporary, phase)
                temporary.replace(target)
            finally:
                temporary.unlink(missing_ok=True)
    return validate_dataset(data_dir, GROCERY_NAME, {
        "source": f"https://github.com/THUwangcy/ReChorus/tree/{UPSTREAM_COMMIT}/data/{GROCERY_NAME}",
        "processing": "Pinned upstream 5-core Amazon Grocery CSVs; missing files downloaded and all source SHA-256 verified",
        "expected_source_sha256": GROCERY_SHA256,
        "accepted_windows_checkout_sha256": GROCERY_CRLF_SHA256,
        "split": "Per-user chronological leave-one-out: last interaction test, penultimate dev",
    })


def download_movielens(data_dir: Path) -> Path:
    raw_dir = data_dir / "_raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    archive = raw_dir / "ml-1m.zip"
    if not archive.exists():
        temporary = archive.with_suffix(".zip.part")
        try:
            download_https(MOVIELENS_URL, temporary)
            with zipfile.ZipFile(temporary) as bundle:
                if "ml-1m/ratings.dat" not in bundle.namelist():
                    raise ValueError("Downloaded archive does not contain ml-1m/ratings.dat")
            temporary.replace(archive)
        except Exception:
            temporary.unlink(missing_ok=True)
            raise
    return archive


def read_movielens_archive(archive: Path) -> tuple[pd.DataFrame, str]:
    # Read one exact member through ZipFile.open; never extract an archive path.
    with zipfile.ZipFile(archive) as bundle:
        members = [info for info in bundle.infolist() if info.filename == "ml-1m/ratings.dat"]
        if len(members) != 1:
            raise ValueError("Expected exactly one ml-1m/ratings.dat archive member")
        if members[0].file_size > 100 * 1024 * 1024:
            raise ValueError("Unexpectedly large MovieLens ratings member")
        with bundle.open(members[0]) as source:
            payload = source.read()
    from io import BytesIO
    frame = pd.read_csv(BytesIO(payload), sep="::", engine="python", header=None,
                        names=["original_user_id", "original_item_id", "rating", "time"],
                        dtype={"original_user_id": str, "original_item_id": str,
                               "rating": float, "time": np.int64})
    if frame.isna().any().any():
        raise ValueError("MovieLens source contains missing values")
    frame["_source_row"] = np.arange(len(frame), dtype=np.int64)
    return frame, hashlib.sha256(payload).hexdigest()


def positive_five_core(frame: pd.DataFrame) -> pd.DataFrame:
    """Iterative 5-core using positive counts, retaining ratings for surviving IDs.

    Keeping low ratings until the later TopK selection mirrors the official
    notebook's day origin (computed from all surviving ratings).
    """
    selected = frame.copy()
    while True:
        positives = selected.loc[selected.rating >= 4]
        users = positives.original_user_id.value_counts()
        items = positives.original_item_id.value_counts()
        keep_users = users.index[users >= 5]
        keep_items = items.index[items >= 5]
        reduced = selected.loc[selected.original_user_id.isin(keep_users) &
                               selected.original_item_id.isin(keep_items)].copy()
        if len(reduced) == len(selected):
            if reduced.empty:
                raise ValueError("No interactions remain after positive 5-core filtering")
            return reduced
        selected = reduced


def split_movielens(frame: pd.DataFrame) -> tuple[dict[str, pd.DataFrame], dict]:
    selected = positive_five_core(frame)
    utc_days = selected.time // 86400
    origin = int(utc_days.min())
    selected["_day"] = utc_days - origin
    positive = selected.loc[selected.rating >= 4].copy()
    max_day = int(positive._day.max())
    split1, split2 = int(max_day * 0.8), int(max_day * 0.9)
    train = positive.loc[positive._day <= split1].copy()
    dev = positive.loc[(positive._day > split1) & (positive._day <= split2)].copy()
    test = positive.loc[positive._day > split2].copy()
    train_users = set(train.original_user_id)
    train_items = set(train.original_item_id)
    dropped = {}
    splits = {"train": train}
    for phase, frame_part in (("dev", dev), ("test", test)):
        known = frame_part.loc[frame_part.original_user_id.isin(train_users) &
                               frame_part.original_item_id.isin(train_items)].copy()
        dropped[phase] = len(frame_part) - len(known)
        splits[phase] = known
    all_selected = pd.concat(splits.values())
    # Original IDs are strings, matching the official notebook's lexicographic map.
    user_map = {uid: i + 1 for i, uid in enumerate(sorted(all_selected.original_user_id.unique()))}
    item_map = {iid: i + 1 for i, iid in enumerate(sorted(all_selected.original_item_id.unique()))}
    for phase, part in splits.items():
        part["user_id"] = part.original_user_id.map(user_map)
        part["item_id"] = part.original_item_id.map(item_map)
        splits[phase] = part.sort_values(["time", "_source_row"], kind="mergesort")
    metadata = {
        "raw_interactions": len(frame),
        "after_five_core_all_ratings": len(selected),
        "after_five_core_positive_interactions": len(positive),
        "positive_rating_threshold": 4,
        "five_core": "Iterate until all retained users/items have at least 5 positive interactions",
        "timezone": "UTC (explicit for portable day boundaries; upstream notebook uses host-local time)",
        "day_origin_unix_day": origin,
        "max_positive_day": max_day,
        "train_last_day_inclusive": split1,
        "dev_last_day_inclusive": split2,
        "split": "Global calendar-day span at int(max_day*0.8) and int(max_day*0.9); not interaction quantiles",
        "cold_start_heldout_rows_removed": dropped,
        "tie_break": "Original ratings.dat row order within equal timestamps",
        "user_id_map": user_map,
        "item_id_map": item_map,
    }
    return splits, metadata


def write_splits(folder: Path, splits: dict[str, pd.DataFrame]) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for phase, frame in splits.items():
        if frame.empty:
            raise ValueError(f"No {phase} interactions after preprocessing")
        target = folder / (phase + ".csv")
        temporary = target.with_suffix(".csv.tmp")
        frame[["user_id", "item_id", "time"]].to_csv(temporary, sep="\t", index=False)
        temporary.replace(target)


def prepare_movielens(data_dir: Path) -> dict:
    archive = download_movielens(data_dir)
    ratings, ratings_hash = read_movielens_archive(archive)
    splits, metadata = split_movielens(ratings)
    folder = data_dir / MOVIELENS_NAME
    write_splits(folder, splits)
    with zipfile.ZipFile(archive) as bundle:
        if "ml-1m/README" in bundle.namelist():
            # Retain the source's usage conditions and citation beside derived CSVs.
            readme_info = bundle.getinfo("ml-1m/README")
            if readme_info.file_size > 1024 * 1024:
                raise ValueError("Unexpectedly large MovieLens README member")
            (folder / "SOURCE_README.txt").write_bytes(bundle.read(readme_info))
    for key in ("user_id_map", "item_id_map"):
        atomic_json(folder / (key + ".json"), metadata.pop(key))
    metadata.update({
        "source": MOVIELENS_URL,
        "source_archive_sha256": sha256_file(archive),
        "ratings_dat_sha256": ratings_hash,
        "reference": f"https://github.com/THUwangcy/ReChorus/blob/{UPSTREAM_COMMIT}/data/MovieLens_1M/MovieLens-1M.ipynb",
        "differences_from_notebook": [
            "UTC day boundaries replace machine-dependent local timezone",
            "Stable original-row tie ordering and interaction-only output",
            "No sampled-negative/context columns; evaluation uses all items with causal history filtering",
        ],
    })
    return validate_dataset(data_dir, MOVIELENS_NAME, metadata)


def prepare_toy(data_dir: Path) -> dict:
    splits = {phase: [] for phase in ("train", "dev", "test")}
    for uid in range(1, 13):
        # Every item is observed in training. Repetition tests retaining a repeated target.
        for position in range(12):
            item = ((uid - 1) * 2 + position) % 24 + 1
            phase = "train" if position < 10 else "dev" if position == 10 else "test"
            splits[phase].append((uid, item, 1_000_000 + position * 100 + uid))
    frames = {phase: pd.DataFrame(rows, columns=["user_id", "item_id", "time"])
              for phase, rows in splits.items()}
    write_splits(data_dir / TOY_NAME, frames)
    return validate_dataset(data_dir, TOY_NAME, {
        "source": "Deterministically generated synthetic smoke-test data",
        "purpose": "Software verification only; never report these scores as research findings",
    })


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("grocery", "movielens", "all", "toy"), default="all")
    parser.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "data")
    args = parser.parse_args(argv)
    args.data_dir.mkdir(parents=True, exist_ok=True)
    names = ("grocery", "movielens") if args.dataset == "all" else (args.dataset,)
    for name in names:
        result = {"grocery": prepare_grocery, "movielens": prepare_movielens, "toy": prepare_toy}[name](args.data_dir)
        print(json.dumps({"dataset": result["dataset"], "users": result["users"], "items": result["items"],
                          "splits": result["splits"],
                          "manifest": str(args.data_dir / result["dataset"] / "manifest.json")}, indent=2))


if __name__ == "__main__":
    main()
