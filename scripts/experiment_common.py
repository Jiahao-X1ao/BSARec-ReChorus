"""Shared, dependency-free helpers for reproducible experiment orchestration."""

from __future__ import annotations

import ast
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
METRICS = ("HR@5", "HR@10", "HR@20", "NDCG@5", "NDCG@10", "NDCG@20")
MODELS = ("BSARec", "SASRecCE", "GRU4RecCE")
TRANSFER_PARAMS = (
    "batch_size", "lr", "weight_decay", "emb_size", "history_max", "num_layers",
    "num_heads", "alpha", "c", "beta_mode", "learnable_alpha", "dropout", "hidden_size", "grad_clip",
)
# Exclude operational settings only. Unknown settings remain part of grouping,
# so a newly introduced scientific option cannot silently merge different runs.
OPERATIONAL_KEYS = {
    "output_dir", "data_dir", "device", "num_workers", "num_threads", "eval_batch_size", "resume", "eval_only",
    "selection_only", "kind", "variant", "model", "dataset", "seed", "max_train_examples",
    "max_eval_examples", "log_interval", "checkpoint", "data_path", "model_path",
}
INACTIVE_PARAMS = {
    "BSARec": {"hidden_size"},
    "SASRecCE": {"hidden_size", "alpha", "c", "beta_mode", "learnable_alpha"},
    "GRU4RecCE": {"num_heads", "num_layers", "dropout", "alpha", "c", "beta_mode", "learnable_alpha"},
}


def canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8-sig") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return value


def save_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(value, handle, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        handle.write("\n")
    os.replace(temporary, path)


def project_path(value: str | Path) -> Path:
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (PROJECT_ROOT / path).resolve()


def stable_hash(value: Any) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()[:12]


def fingerprint_data(folder: Path) -> str:
    """Match course_main exactly; filenames and raw CSV bytes define identity."""
    digest = hashlib.sha256()
    for name in ("train.csv", "dev.csv", "test.csv"):
        digest.update(name.encode())
        with (folder / name).open("rb") as handle:
            for chunk in iter(lambda: handle.read(2 ** 20), b""):
                digest.update(chunk)
    return digest.hexdigest()


def fingerprint_source(root: Path = PROJECT_ROOT) -> str:
    """Match course_main without importing torch or the training entry point."""
    digest = hashlib.sha256()
    for path in sorted((root / "src").rglob("*.py")):
        digest.update(path.relative_to(root).as_posix().encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def current_protocol(root: Path = PROJECT_ROOT) -> str:
    """Read the protocol constant as syntax, without executing training code."""
    path = root / "src" / "helpers" / "CourseRunner.py"
    tree = ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(path))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(target, ast.Name) and target.id == "PROTOCOL" for target in node.targets):
            value = ast.literal_eval(node.value)
            if isinstance(value, str) and value:
                return value
    raise ValueError(f"Cannot read a literal PROTOCOL constant from {path}")


def result_paths(inputs: list[str | Path]) -> list[Path]:
    paths: set[Path] = set()
    for item in inputs:
        path = project_path(item)
        if not path.exists():
            raise ValueError(f"Result path does not exist: {path}")
        if path.is_file():
            if path.name != "result.json":
                raise ValueError(f"Expected result.json or a directory: {path}")
            paths.add(path)
        else:
            paths.update(candidate.resolve() for candidate in path.rglob("result.json"))
    return sorted(paths, key=str)


def effective_params(config: dict, model: str) -> dict:
    excluded = OPERATIONAL_KEYS | INACTIVE_PARAMS.get(model, set())
    return {key: value for key, value in config.items() if key not in excluded}


def transferable_params(config: dict, model: str) -> dict:
    inactive = INACTIVE_PARAMS.get(model, set())
    return {key: config[key] for key in TRANSFER_PARAMS if key in config and key not in inactive}


def finite_number(value: Any, field: str, path: Path) -> float:
    if isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value):
        raise ValueError(f"Missing or non-finite {field} in {path}")
    return float(value)


def validate_identity(result: dict, path: Path) -> None:
    if result.get("schema_version") != 1:
        raise ValueError(f"Unsupported or missing result schema_version: {path}")
    if not isinstance(result.get("config"), dict):
        raise ValueError(f"Missing complete configuration: {path}")
    for key in ("dataset", "model", "seed"):
        if key not in result or result["config"].get(key) != result[key]:
            raise ValueError(f"Result/config {key} mismatch: {path}")
    if result["model"] not in MODELS:
        raise ValueError(f"Unknown model in {path}: {result['model']}")
    if not isinstance(result.get("protocol"), str) or not result["protocol"]:
        raise ValueError(f"Missing evaluation protocol: {path}")
    if not result.get("data_fingerprint"):
        raise ValueError(f"Missing data fingerprint: {path}")


def assert_compatible_dataset(seen: dict, result: dict, path: Path) -> None:
    identity = (result["protocol"], canonical_json(result["data_fingerprint"]), result.get("source_fingerprint"))
    dataset = result["dataset"]
    if dataset in seen and seen[dataset] != identity:
        raise ValueError(
            f"Mixed evaluation protocols, data fingerprints, or source fingerprints for {dataset}: {path}. "
            "Summarize/select each experiment separately; do not merge them."
        )
    seen[dataset] = identity
