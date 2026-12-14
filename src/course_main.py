"""Explicit entry point for the course's ReChorus CE experiment extensions."""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import logging
import math
import os
import platform
import random
import sys
import traceback
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import pandas as pd
import torch

from helpers.CourseRunner import CourseRunner, PROTOCOL, atomic_json
from helpers.CourseSeqReader import CourseSeqReader, CourseDataset

ROOT = Path(__file__).resolve().parents[1]
MODELS = ("BSARec", "SASRecCE", "GRU4RecCE")


def project_path(value):
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (ROOT / path).resolve()


def parser():
    p = argparse.ArgumentParser(description="BSARec reproduction with ReChorus; full-item CE and causal evaluation")
    p.add_argument("--model", choices=MODELS, default="BSARec")
    p.add_argument("--dataset", default="Grocery_and_Gourmet_Food")
    p.add_argument("--data-dir", default="data")
    p.add_argument("--output-dir", required=True)
    p.add_argument("--seed", type=int, default=2024)
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--patience", type=int, default=20)
    p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="cuda")
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--eval-batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=0.0)
    p.add_argument("--emb-size", type=int, default=64)
    p.add_argument("--history-max", type=int, default=50)
    p.add_argument("--num-layers", type=int, default=2)
    p.add_argument("--num-heads", type=int, default=2)
    p.add_argument("--hidden-size", type=int, default=64)
    p.add_argument("--alpha", type=float, default=0.5)
    p.add_argument("--c", type=int, default=5)
    p.add_argument("--beta-mode", choices=("vector", "scalar", "zero", "one"), default="vector")
    p.add_argument("--learnable-alpha", type=int, choices=(0, 1), default=0)
    p.add_argument("--dropout", type=float, default=0.5)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--num-threads", type=int, default=4)
    p.add_argument("--max-train-examples", type=int, default=0)
    p.add_argument("--max-eval-examples", type=int, default=0)
    p.add_argument("--kind", choices=("formal", "smoke", "tuning"), default="formal")
    p.add_argument("--variant", default="main")
    p.add_argument("--selection-only", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--eval-only", action="store_true")
    p.add_argument("--checkpoint", default="")
    return p


def fingerprint_data(folder):
    digest = hashlib.sha256()
    for name in ("train.csv", "dev.csv", "test.csv"):
        path = folder / name
        digest.update(name.encode())
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(2 ** 20), b""):
                digest.update(chunk)
    manifest = folder / "manifest.json"
    if manifest.exists():
        # A semantic manifest is recorded separately; file bytes define the sample identity.
        logging.info("Data provenance: %s", manifest)
    return digest.hexdigest()


def fingerprint_source():
    digest = hashlib.sha256()
    paths = sorted((ROOT / "src").rglob("*.py"))
    for path in paths:
        digest.update(path.relative_to(ROOT).as_posix().encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def validate(args, p):
    for key in ("epochs", "patience", "batch_size", "eval_batch_size", "emb_size", "history_max",
                "num_layers", "num_heads", "hidden_size", "num_threads"):
        if getattr(args, key) <= 0:
            p.error(f"--{key.replace('_', '-')} must be positive")
    if args.seed < 0 or args.seed >= 2 ** 32 - 1:
        p.error("seed must be in [0, 2**32-2]")
    if args.num_workers < 0 or args.max_train_examples < 0 or args.max_eval_examples < 0:
        p.error("Worker and example counts must be nonnegative")
    if not all(math.isfinite(v) for v in (args.lr, args.grad_clip, args.weight_decay, args.dropout, args.alpha)):
        p.error("Floating-point arguments must be finite")
    if args.lr <= 0 or args.grad_clip <= 0 or args.weight_decay < 0 or not 0 <= args.dropout < 1:
        p.error("Invalid learning rate, gradient clipping, weight decay or dropout")
    if not 0 <= args.alpha <= 1 or not 1 <= args.c <= args.history_max:
        p.error("alpha must be in [0,1] and c in [1,history_max]")
    if args.model != "GRU4RecCE" and args.emb_size % args.num_heads:
        p.error("emb-size must be divisible by num-heads")
    if args.learnable_alpha and not 0 < args.alpha < 1:
        p.error("Learnable alpha initialization must be strictly between 0 and 1")
    if args.resume and args.eval_only:
        p.error("Use either --resume or --eval-only")
    if args.checkpoint and not args.eval_only:
        p.error("--checkpoint is only for --eval-only")
    if Path(args.dataset).name != args.dataset or args.dataset in (".", ".."):
        p.error("dataset must be a directory name, not a path")
    if args.max_train_examples or args.max_eval_examples or "toy" in args.dataset.lower():
        args.kind = "smoke"
    elif args.selection_only:
        args.kind = "tuning"
    if args.kind == "tuning":
        args.selection_only = True


def execute(argv=None):
    p = parser()
    args = p.parse_args(argv)
    validate(args, p)
    requested_device = args.device
    if args.device == "auto":
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.device == "cuda" and not torch.cuda.is_available():
        p.error("CUDA is unavailable. Install a compatible GPU PyTorch build on the 5070 PC, or use --device cpu for checks.")
    args.data_dir = str(project_path(args.data_dir))
    args.output_dir = str(project_path(args.output_dir))
    if args.checkpoint:
        args.checkpoint = str(project_path(args.checkpoint))
    output = Path(args.output_dir)
    if output.exists() and any(output.iterdir()) and not (args.resume or args.eval_only):
        p.error("Output directory is not empty. Use a new run directory or --resume; files will not be overwritten.")
    if args.resume and not (output / "last.pt").exists():
        p.error("--resume requires last.pt in the output directory")
    output.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", force=True,
                        handlers=[logging.FileHandler(output / "run.log", encoding="utf-8"), logging.StreamHandler()])
    config = vars(args).copy()
    torch.set_num_threads(args.num_threads)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if args.device == "cuda":
        torch.cuda.manual_seed_all(args.seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    environment = {"python": sys.version, "platform": platform.platform(), "torch": torch.__version__,
                   "numpy": np.__version__, "pandas": pd.__version__, "cuda_build": torch.version.cuda,
                   "requested_device": requested_device, "device": args.device,
                   "gpu": torch.cuda.get_device_name(0) if args.device == "cuda" else None,
                   "deterministic_algorithms": True, "precision": "float32", "command": sys.argv,
                   "upstream_commit": "c164ec4303cc20ddcfbd1b57de366a481811d1e5"}
    try:
        fingerprint = fingerprint_data(Path(args.data_dir) / args.dataset)
        source_fingerprint = fingerprint_source()
        # Supply ReChorus base constructor's attributes without importing all unrelated models.
        args.path, args.sep = args.data_dir, "\t"
        args.buffer, args.num_neg, args.test_all = 0, 0, 1
        args.model_path = str(output / "best.pt")
        corpus = CourseSeqReader(args)
        data = {phase: CourseDataset(corpus, phase, args.history_max,
                    args.max_train_examples if phase == "train" else args.max_eval_examples)
                for phase in ("train", "dev", "test")}
        if any(len(dataset) == 0 for dataset in data.values()):
            raise ValueError("Every split must have at least one target with a nonempty history")
        model_cls = getattr(importlib.import_module(f"models.sequential.{args.model}"), args.model)
        model = model_cls(args, corpus).to(args.device)
        runner = CourseRunner(args, config, fingerprint, source_fingerprint)
        if args.eval_only:
            result = runner.evaluate_checkpoint(data, model)
        else:
            if args.resume:
                # Validate before changing any completed result or saved provenance.
                previous = runner._load(output / "last.pt")
                runner._load(output / "best.pt")
                if args.epochs < previous["epoch"]:
                    raise ValueError("--epochs is less than completed checkpoint epochs")
            # Existing resume provenance is retained in the checkpoint; each invocation is logged.
            atomic_json(output / ("resume_config.json" if args.resume else "config.json"), config)
            atomic_json(output / ("resume_environment.json" if args.resume else "environment.json"), environment)
            atomic_json(output / "data_statistics.json", corpus.split_statistics)
            atomic_json(output / "result.json", {"schema_version": 1, "status": "running", "config": config,
                        "kind": args.kind, "data_fingerprint": fingerprint, "source_fingerprint": source_fingerprint,
                        "protocol": PROTOCOL})
            result = runner.train(data, model)
        logging.info("Completed %s / %s (%s): %s", args.model, args.dataset, args.kind,
                     json.dumps(result.get("test", result), ensure_ascii=False))
        return result
    except Exception as error:
        # Keep an already completed result intact if a re-evaluation/resume preflight fails.
        atomic_json(output / "failure.json", {"error": str(error), "type": type(error).__name__,
                                             "traceback": traceback.format_exc(), "config": config})
        logging.exception("Run failed; details saved in failure.json")
        raise


if __name__ == "__main__":
    execute()
