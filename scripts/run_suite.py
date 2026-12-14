"""Run a reproducible experiment matrix, with guarded restart and result reuse."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import re
import subprocess
import sys
from pathlib import Path

try:
    from .experiment_common import (
        MODELS, PROJECT_ROOT, current_protocol, fingerprint_data, fingerprint_source,
        load_json, project_path, save_json, stable_hash,
    )
except ImportError:
    from experiment_common import (
        MODELS, PROJECT_ROOT, current_protocol, fingerprint_data, fingerprint_source,
        load_json, project_path, save_json, stable_hash,
    )

CLI_KEYS = {
    "model", "dataset", "data_dir", "output_dir", "seed", "epochs", "patience", "device",
    "batch_size", "eval_batch_size", "lr", "weight_decay", "emb_size", "history_max",
    "num_layers", "num_heads", "alpha", "c", "beta_mode", "learnable_alpha", "dropout",
    "hidden_size", "grad_clip", "num_workers", "num_threads", "kind", "variant", "max_train_examples", "max_eval_examples",
}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def safe_name(value: str) -> str:
    name = re.sub(r"[^a-zA-Z0-9_.-]", "_", str(value))
    if not name or name in {".", ".."}:
        raise ValueError(f"Invalid run name: {value!r}")
    return name


def build_plan(
    spec: dict,
    output_root: Path,
    data_dir: Path,
    selected: dict | None = None,
    device: str | None = None,
    allow_defaults: bool = False,
) -> list[dict]:
    if spec.get("schema_version") != 1:
        raise ValueError("Suite requires schema_version=1")
    kind = spec.get("kind")
    if kind not in {"formal", "smoke", "tuning"}:
        raise ValueError("Suite kind must be formal, smoke, or tuning")
    if spec.get("requires_selected") and selected is None and not allow_defaults:
        raise ValueError("This suite requires --selected configs/selected.json; use --allow-defaults only intentionally")
    if selected is not None and (
        selected.get("schema_version") != 1 or selected.get("selection_metric") != "validation.NDCG@10"
    ):
        raise ValueError("Selected parameters must come from select_configs.py using validation.NDCG@10")
    defaults = spec.get("defaults", {})
    if not isinstance(defaults, dict):
        raise ValueError("Suite defaults must be an object")
    for field in ("datasets", "models", "seeds"):
        values = spec.get(field)
        if not isinstance(values, list) or not values or len(set(values)) != len(values):
            raise ValueError(f"Suite {field} must be a nonempty list without duplicates")
    if any(model not in MODELS for model in spec["models"]):
        raise ValueError(f"Supported models: {MODELS}")
    if any(isinstance(seed, bool) or not isinstance(seed, int) for seed in spec["seeds"]):
        raise ValueError("Seeds must be integers")
    variants = spec.get("variants", [{"name": "main", "params": {}}])
    if not isinstance(variants, list) or not variants:
        raise ValueError("variants must be a nonempty list")
    plan = []
    used_ids = set()
    suite_name = safe_name(spec.get("name", "suite"))
    for dataset in spec["datasets"]:
        for model in spec["models"]:
            reference = None
            if selected is not None:
                reference = selected.get("selected", {}).get(dataset, {}).get(model)
                if reference is None:
                    raise ValueError(f"Missing selected parameters for {dataset}/{model}")
                if not isinstance(reference.get("params"), dict):
                    raise ValueError(f"Invalid selected parameters for {dataset}/{model}")
            candidates = spec.get("candidates", {}).get(model, [{}])
            if not candidates:
                raise ValueError(f"No candidates for {model}")
            for candidate_index, candidate in enumerate(candidates, 1):
                for variant in variants:
                    variant_name = variant["name"]
                    if len(candidates) > 1:
                        variant_name = f"{variant_name}{candidate_index:02d}"
                    for seed in spec["seeds"]:
                        params = dict(defaults)
                        if reference:
                            params.update(reference["params"])
                        params.update(candidate)
                        # Ablations intentionally override the selected BSARec
                        # setting only after reusing its remaining parameters.
                        params.update(variant.get("params", {}))
                        params.update({
                            "model": model, "dataset": dataset, "seed": seed,
                            "device": device or params.get("device", "cuda"),
                            "kind": kind, "variant": variant_name,
                            "selection_only": kind == "tuning", "data_dir": str(data_dir.resolve()),
                        })
                        unknown = set(params) - CLI_KEYS - {"selection_only"}
                        if unknown:
                            raise ValueError(f"Unknown single-run parameters: {sorted(unknown)}")
                        limited = bool(params.get("max_train_examples") or params.get("max_eval_examples"))
                        if kind != "smoke" and limited:
                            raise ValueError("Example limits are only allowed in a smoke suite")
                        if kind == "smoke" and not limited:
                            raise ValueError("Smoke suite must set max_train_examples and/or max_eval_examples")
                        identity = stable_hash(params)
                        run_id = "--".join((safe_name(dataset), model, safe_name(variant_name), f"s{seed}", identity))
                        if run_id in used_ids:
                            raise ValueError(f"Duplicated run configuration: {run_id}")
                        used_ids.add(run_id)
                        params["output_dir"] = str((output_root / suite_name / run_id).resolve())
                        plan.append({
                            "id": run_id, "parameters": params,
                            "selected_reference": {
                                "protocol": reference["protocol"],
                                "data_fingerprint": reference["data_fingerprint"],
                                "source_fingerprint": reference.get("source_fingerprint"),
                            } if reference else None,
                        })
    return plan


def same_parameter(key: str, actual: object, expected: object) -> bool:
    if key == "device" and expected == "auto":
        return actual in {"cpu", "cuda"}
    if key in {"data_dir", "output_dir"}:
        return isinstance(actual, str) and project_path(actual) == project_path(str(expected))
    return actual == expected


def current_provenance(run: dict, cache: dict | None = None) -> dict:
    cache = {} if cache is None else cache
    folder = Path(run["parameters"]["data_dir"]) / run["parameters"]["dataset"]
    data_key = ("data", str(folder.resolve()))
    if data_key not in cache:
        cache[data_key] = fingerprint_data(folder)
    if "source" not in cache:
        cache["source"] = fingerprint_source()
    if "protocol" not in cache:
        cache["protocol"] = current_protocol()
    return {"protocol": cache["protocol"], "data_fingerprint": cache[data_key], "source_fingerprint": cache["source"]}


def check_result(result: dict, run: dict, current: dict | None = None) -> tuple[bool, str]:
    if result.get("schema_version") != 1 or result.get("status") != "completed":
        return False, "missing schema_version=1 or completed status"
    params = run["parameters"]
    if result.get("kind") != params["kind"]:
        return False, "result kind differs"
    for key in ("dataset", "model", "seed"):
        if result.get(key) != params[key]:
            return False, f"result {key} differs"
    config = result.get("config")
    if not isinstance(config, dict):
        return False, "missing complete configuration"
    for key, expected in params.items():
        if key not in config or not same_parameter(key, config[key], expected):
            return False, f"configuration differs at {key}: {config.get(key)!r} != {expected!r}"
    if params["kind"] == "tuning" and result.get("test") is not None:
        return False, "tuning unexpectedly contains test metrics"
    if params["kind"] == "formal" and not isinstance(result.get("test"), dict):
        return False, "formal result has no test metrics"
    reference = run.get("selected_reference")
    if reference:
        for key in ("protocol", "data_fingerprint", "source_fingerprint"):
            if result.get(key) != reference[key]:
                return False, f"{key} differs from selected tuning data/protocol"
    if current:
        for key, value in current.items():
            if result.get(key) != value:
                return False, f"{key} differs from current source/data/protocol"
    return True, "configuration and completed result match"


def make_command(run: dict, python: str = sys.executable, resume: bool = False) -> list[str]:
    command = [python, str(PROJECT_ROOT / "scripts" / "run.py")]
    for key, value in sorted(run["parameters"].items()):
        if key == "selection_only":
            if value:
                command.append("--selection-only")
            continue
        if key not in CLI_KEYS:
            raise ValueError(f"Unknown run option: {key}")
        command.extend(["--" + key.replace("_", "-"), str(int(value)) if isinstance(value, bool) else str(value)])
    if resume:
        command.append("--resume")
    return command


def execute_run(run: dict, python: str, resume: bool, provenance_cache: dict | None = None) -> dict:
    current = current_provenance(run, provenance_cache)
    reference = run.get("selected_reference")
    if reference:
        for key, value in current.items():
            if reference.get(key) != value:
                raise ValueError(f"Selected tuning {key} differs from current source/data/protocol; rerun tuning before formal training")
    directory = Path(run["parameters"]["output_dir"])
    result_path = directory / "result.json"
    # Keep planning metadata outside the run directory: run.py deliberately
    # refuses to overwrite a nonempty fresh output directory.
    metadata_path = directory.parent / ".plans" / (run["id"] + ".json")
    if result_path.exists():
        previous = load_json(result_path)
        if previous.get("status") == "completed":
            matches, reason = check_result(previous, run, current)
            if not matches:
                raise ValueError(f"Refusing to reuse/overwrite {result_path}: {reason}")
            return {"state": "skipped", "reason": reason, "result": str(result_path)}
    has_files = directory.exists() and any(directory.iterdir())
    if has_files:
        if not resume:
            raise ValueError(f"Incomplete run exists: {directory}. Use --resume to continue it")
        if not metadata_path.exists() or load_json(metadata_path) != run:
            raise ValueError(f"Cannot safely resume: planned configuration differs or is missing in {directory}")
        if not (directory / "last.pt").exists():
            raise ValueError(f"Cannot resume {directory}: no last.pt checkpoint. Preserve logs and choose a new --output-dir")
    save_json(metadata_path, run)
    # run.py owns checkpoint validity; only ask it to resume when one exists.
    has_checkpoint = (directory / "last.pt").exists()
    command = make_command(run, python, resume=resume and has_checkpoint)
    save_json(directory.parent / ".commands" / (run["id"] + ".json"), {"argv": command, "cwd": str(PROJECT_ROOT)})
    completed = subprocess.run(command, cwd=PROJECT_ROOT, check=False)
    if completed.returncode != 0:
        return {"state": "failed", "exit_code": completed.returncode, "reason": "single run returned nonzero"}
    if not result_path.exists():
        return {"state": "failed", "reason": "single run did not write result.json"}
    matches, reason = check_result(load_json(result_path), run, current)
    if not matches:
        return {"state": "failed", "reason": reason, "result": str(result_path)}
    return {"state": "completed", "result": str(result_path)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="Suite JSON; relative paths start at the project root")
    parser.add_argument("--selected", help="Parameters generated by select_configs.py")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--output-dir", default="runs")
    parser.add_argument("--device", choices=("cpu", "cuda", "auto"), default=None)
    parser.add_argument("--python", default=sys.executable, help="Python executable used for child processes")
    parser.add_argument("--allow-defaults", action="store_true", help="Explicitly run formal suites without tuning selection")
    parser.add_argument("--resume", action="store_true", help="Resume incomplete matching runs; completed matches are skipped")
    parser.add_argument("--continue-on-error", action="store_true", help="Attempt remaining runs after failures; still exits nonzero")
    parser.add_argument("--dry-run", action="store_true", help="Write plan and commands without launching training")
    args = parser.parse_args(argv)
    try:
        spec = load_json(project_path(args.config))
        selected = load_json(project_path(args.selected)) if args.selected else None
        plan = build_plan(spec, project_path(args.output_dir), project_path(args.data_dir), selected, args.device, args.allow_defaults)
        suite_dir = project_path(args.output_dir) / safe_name(spec.get("name", "suite"))
        manifest = {
            "schema_version": 1, "suite": spec.get("name"), "kind": spec["kind"],
            "started_at": utc_now(), "status": "planned" if args.dry_run else "running",
            "config_file": str(project_path(args.config)), "config": spec,
            "selected_file": str(project_path(args.selected)) if args.selected else None,
            "allow_defaults": args.allow_defaults, "run_count": len(plan),
            "runs": [{**run, "state": "pending", "command": make_command(run, args.python)} for run in plan],
        }
        manifest_path = suite_dir / ("plan.json" if args.dry_run else "manifest.json")
        save_json(manifest_path, manifest)
        if args.dry_run:
            print(f"Planned {len(plan)} {spec['kind']} runs: {manifest_path}")
            return 0
        failed = False
        provenance_cache: dict = {}
        for index, run in enumerate(plan):
            print(f"[{index + 1}/{len(plan)}] {run['id']}", flush=True)
            entry = manifest["runs"][index]
            entry["started_at"] = utc_now()
            entry["state"] = "running"
            save_json(manifest_path, manifest)
            try:
                outcome = execute_run(run, args.python, args.resume, provenance_cache)
            except (ValueError, OSError) as exc:
                outcome = {"state": "failed", "reason": str(exc)}
            entry.update(outcome)
            entry["finished_at"] = utc_now()
            save_json(manifest_path, manifest)
            print(f"  {outcome['state']}: {outcome.get('reason', outcome.get('result', ''))}", flush=True)
            if outcome["state"] == "failed":
                failed = True
                if not args.continue_on_error:
                    break
        manifest["status"] = "failed" if failed else "completed"
        manifest["finished_at"] = utc_now()
        save_json(manifest_path, manifest)
        return 1 if failed else 0
    except (ValueError, OSError, KeyError, TypeError) as exc:
        print(f"Suite failed: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
