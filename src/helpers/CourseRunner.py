"""Full-softmax CE training and causal, streaming all-item evaluation for ReChorus.

The original BaseRunner remains available for the upstream models. This runner
does not shuffle candidate IDs or filter future validation/test interactions.
"""
from __future__ import annotations

import csv
import hashlib
import json
import logging
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from helpers.BaseRunner import BaseRunner

PROTOCOL = "course-ce-v1:all-items;prefix-only;repeat-target-retained;tie-item-id;interaction-mean"
KS = (5, 10, 20)
METRICS = tuple(f"{name}@{k}" for k in KS for name in ("HR", "NDCG"))


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    os.replace(temporary, path)


def atomic_checkpoint(path, state):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(state, temporary)
    os.replace(temporary, path)


def identity(config):
    """Fields that must match when resuming; only execution controls may change."""
    ignored = {"output_dir", "data_dir", "epochs", "resume", "eval_only", "checkpoint",
               "device", "num_workers", "num_threads", "eval_batch_size"}
    return {key: value for key, value in config.items() if key not in ignored}


def config_digest(config):
    return hashlib.sha256(json.dumps(identity(config), sort_keys=True).encode()).hexdigest()


def move_batch(batch, device):
    return {key: value.to(device, non_blocking=True) if isinstance(value, torch.Tensor) else value
            for key, value in batch.items()}


def filtered_ranks(scores, targets, full_histories):
    """Rank with earlier observations removed and deterministic item-ID tie breaks.

Current targets are always retained, including repeat-consumption targets.
`full_histories` MUST contain only interactions before each target, not all user
positives or just the model's truncated input. scores is a fresh batch tensor.
"""
    if scores.ndim != 2 or len(targets) != len(scores) or len(full_histories) != len(scores):
        raise ValueError("Score, target and history batch dimensions do not match")
    if not torch.isfinite(scores).all():
        raise FloatingPointError("Non-finite raw evaluation scores")
    if (targets <= 0).any() or (targets >= scores.shape[1]).any():
        raise ValueError("Target IDs must be real items, not padding")
    rows = torch.arange(scores.shape[0], device=scores.device)
    target_scores = scores[rows, targets].clone()
    scores[:, 0] = -torch.inf
    for row, history in enumerate(full_histories):
        if history:
            index = torch.as_tensor(history, dtype=torch.long, device=scores.device)
            if (index <= 0).any() or (index >= scores.shape[1]).any():
                raise ValueError("Invalid item in full history")
            scores[row, index] = -torch.inf
    scores[rows, targets] = target_scores
    item_ids = torch.arange(scores.shape[1], device=scores.device)[None, :]
    ahead = (scores > target_scores[:, None]) | (
        (scores == target_scores[:, None]) & (item_ids < targets[:, None]))
    return ahead.sum(1) + 1


def metrics_from_ranks(ranks):
    ranks = torch.as_tensor(ranks, dtype=torch.float64)
    if ranks.numel() == 0 or (ranks < 1).any():
        raise ValueError("Need at least one positive rank")
    values = {}
    for k in KS:
        hits = (ranks <= k).double()
        values[f"HR@{k}"] = hits.mean().item()
        values[f"NDCG@{k}"] = (hits / torch.log2(ranks + 1)).mean().item()
    return values


def worker_seed(_):
    seed = torch.initial_seed() % (2 ** 32)
    np.random.seed(seed)
    random.seed(seed)


class CourseRunner(BaseRunner):
    """ReChorus Runner extension with an explicit course experiment contract."""

    def __init__(self, args, config, data_fingerprint, source_fingerprint):
        # Deliberately avoid the original BPR Runner's candidate and test logic.
        self.args = args
        self.config = config
        self.data_fingerprint = data_fingerprint
        self.source_fingerprint = source_fingerprint
        self.output = Path(args.output_dir)
        self.device = torch.device(args.device)
        self.generator = torch.Generator().manual_seed(args.seed)
        self.eval_generator = torch.Generator().manual_seed(args.seed + 1)

    def loader(self, dataset, train=False):
        return DataLoader(dataset, batch_size=self.args.batch_size if train else self.args.eval_batch_size,
                          shuffle=train, num_workers=self.args.num_workers,
                          pin_memory=self.device.type == "cuda", drop_last=False,
                          generator=self.generator if train else self.eval_generator,
                          worker_init_fn=worker_seed, collate_fn=dataset.collate_batch)

    @torch.no_grad()
    def evaluate(self, dataset, model, ranks_path=None):
        model.eval()
        sums = {key: 0.0 for key in METRICS}
        count = 0
        started = time.perf_counter()
        handle = open(ranks_path, "w", newline="", encoding="utf-8") if ranks_path else None
        writer = csv.DictWriter(handle, fieldnames=["index", "user_id", "target_id", "rank"]) if handle else None
        if writer:
            writer.writeheader()
        try:
            for batch in self.loader(dataset):
                batch = move_batch(batch, self.device)
                scores = model.score_all(batch)
                ranks = filtered_ranks(scores, batch["target_id"], batch["full_history"]).cpu()
                metrics = metrics_from_ranks(ranks)
                for name in METRICS:
                    sums[name] += metrics[name] * len(ranks)
                count += len(ranks)
                if writer:
                    for index, user, target, rank in zip(batch["index"].cpu().tolist(),
                            batch["user_id"].cpu().tolist(), batch["target_id"].cpu().tolist(), ranks.tolist()):
                        writer.writerow(dict(index=index, user_id=user, target_id=target, rank=rank))
        finally:
            if handle:
                handle.close()
        if count == 0:
            raise ValueError(f"No evaluable examples in {dataset.phase}")
        return {name: value / count for name, value in sums.items()}, time.perf_counter() - started

    def _rng(self):
        return {"python": random.getstate(), "numpy": np.random.get_state(),
                "torch": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
                "loader": self.generator.get_state(), "eval_loader": self.eval_generator.get_state()}

    def _restore_rng(self, states):
        random.setstate(states["python"])
        np.random.set_state(states["numpy"])
        torch.set_rng_state(states["torch"].cpu())
        self.generator.set_state(states["loader"].cpu())
        self.eval_generator.set_state(states["eval_loader"].cpu())
        if self.device.type == "cuda" and states["cuda"]:
            if len(states["cuda"]) != torch.cuda.device_count():
                raise ValueError("Resume needs the same number of visible CUDA devices")
            torch.cuda.set_rng_state_all([state.cpu() for state in states["cuda"]])

    def _load(self, path):
        # These files contain optimizer/RNG state; load only locally created or trusted checkpoints.
        state = torch.load(path, map_location=self.device, weights_only=False)
        if state["data_fingerprint"] != self.data_fingerprint:
            raise ValueError("Dataset fingerprint differs from checkpoint")
        if state["source_fingerprint"] != self.source_fingerprint:
            raise ValueError("Experiment source changed; use a new output directory")
        if identity(state["config"]) != identity(self.config):
            raise ValueError("Training configuration differs from checkpoint; use original settings")
        return state

    def train(self, data, model):
        args = self.args
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        best_score, best_epoch, stale = -math.inf, 0, 0
        best_validation, history, training_seconds = {}, [], 0.0
        start_epoch = 1
        peak_mb = 0.0
        if args.resume:
            state = self._load(self.output / "last.pt")
            model.load_state_dict(state["model"])
            optimizer.load_state_dict(state["optimizer"])
            self._restore_rng(state["rng"])
            best_score, best_epoch, stale = state["best_score"], state["best_epoch"], state["stale"]
            best_validation, history = state["best_validation"], state["history"]
            start_epoch, training_seconds = state["epoch"] + 1, state["training_seconds"]
            peak_mb = state.get("peak_cuda_memory_mb", 0.0)
            if args.epochs < state["epoch"]:
                raise ValueError("--epochs is less than completed checkpoint epochs")
            if not (self.output / "best.pt").exists():
                raise FileNotFoundError("Resume requires both last.pt and best.pt")
            logging.info("Resuming after epoch %d (best epoch %d)", start_epoch - 1, best_epoch)

        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)
        for epoch in range(start_epoch, args.epochs + 1):
            if stale >= args.patience:
                break
            started = time.perf_counter()
            model.train()
            total_loss, examples = 0.0, 0
            for batch in self.loader(data["train"], train=True):
                batch = move_batch(batch, self.device)
                optimizer.zero_grad(set_to_none=True)
                custom_training_loss = getattr(model, "training_loss", None)
                if callable(custom_training_loss):
                    loss = custom_training_loss(batch)
                else:
                    logits = model.score_all(batch)
                    # Padding is not a classification target and not a softmax class.
                    loss = F.cross_entropy(logits[:, 1:], batch["target_id"] - 1)
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Non-finite loss in epoch {epoch}")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip, error_if_nonfinite=True)
                optimizer.step()
                size = batch["target_id"].numel()
                total_loss += loss.detach().item() * size
                examples += size
            if examples == 0:
                raise ValueError("Training split has no non-empty histories")
            train_seconds = time.perf_counter() - started
            training_seconds += train_seconds
            validation, eval_seconds = self.evaluate(data["dev"], model)
            score = validation["NDCG@10"]
            improved = score > best_score
            if improved:
                best_score, best_epoch, stale = score, epoch, 0
                best_validation = validation
            else:
                stale += 1
            row = {"epoch": epoch, "train_loss": total_loss / examples,
                   "train_seconds": train_seconds, "eval_seconds": eval_seconds,
                   **{f"valid_{k}": v for k, v in validation.items()}}
            history.append(row)
            with (self.output / "history.csv").open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(row))
                writer.writeheader()
                writer.writerows(history)
            if self.device.type == "cuda":
                peak_mb = max(peak_mb, torch.cuda.max_memory_allocated(self.device) / 2 ** 20)
            state = {"schema_version": 1, "epoch": epoch, "model": model.state_dict(),
                     "optimizer": optimizer.state_dict(), "rng": self._rng(), "config": self.config,
                     "data_fingerprint": self.data_fingerprint, "source_fingerprint": self.source_fingerprint,
                     "best_score": best_score, "best_epoch": best_epoch, "best_validation": best_validation,
                     "stale": stale, "history": history, "training_seconds": training_seconds,
                     "peak_cuda_memory_mb": peak_mb}
            if improved:
                atomic_checkpoint(self.output / "best.pt", state)
            atomic_checkpoint(self.output / "last.pt", state)
            logging.info("Epoch %d | loss %.6f | validation NDCG@10 %.6f | train %.2fs | best %d",
                         epoch, row["train_loss"], score, train_seconds, best_epoch)
        if not history:
            raise ValueError("No epochs completed")
        best = self._load(self.output / "best.pt")
        model.load_state_dict(best["model"])
        return self.finish(data, model, best_epoch, best_validation, training_seconds, history, peak_mb)

    def finish(self, data, model, best_epoch, best_validation, training_seconds, history, peak_mb):
        # Test is deliberately absent from tuning and from the epoch-selection loop.
        test_metrics, test_seconds = None, None
        if not self.args.selection_only:
            test_metrics, test_seconds = self.evaluate(data["test"], model, self.output / "test_ranks.csv")
        validation, _ = self.evaluate(data["dev"], model, self.output / "validation_ranks.csv")
        if any(abs(validation[name] - best_validation[name]) > 1e-6 for name in METRICS):
            raise RuntimeError("Reloaded checkpoint validation differs from recorded best metrics")
        diagnostics = {}
        for name, parameter in model.named_parameters():
            if name.endswith("sqrt_beta"):
                diagnostics[name.replace("sqrt_beta", "effective_beta")] = parameter.detach().square().cpu().tolist()
            elif name.endswith("alpha_logit"):
                diagnostics[name.replace("alpha_logit", "effective_alpha")] = parameter.detach().sigmoid().cpu().tolist()
        atomic_json(self.output / "learned_parameters.json", diagnostics)
        result = {"schema_version": 1, "status": "completed", "kind": self.args.kind,
                  "config": self.config, "dataset": self.args.dataset, "model": self.args.model,
                  "variant": self.args.variant, "seed": self.args.seed,
                  "best_epoch": best_epoch, "best_validation": validation, "test": test_metrics,
                  "parameter_count": sum(p.numel() for p in model.parameters() if p.requires_grad),
                  "training_seconds": training_seconds, "test_seconds": test_seconds,
                  "peak_cuda_memory_mb": peak_mb, "epochs_ran": len(history),
                  "early_stopped": len(history) < self.args.epochs,
                  "data_fingerprint": self.data_fingerprint, "source_fingerprint": self.source_fingerprint,
                  "protocol": PROTOCOL, "split_sizes": {p: len(d) for p, d in data.items()},
                  "no_history_exclusions": {p: d.filtered_count for p, d in data.items()}}
        atomic_json(self.output / "result.json", result)
        return result

    def evaluate_checkpoint(self, data, model):
        path = Path(self.args.checkpoint) if self.args.checkpoint else self.output / "best.pt"
        state = self._load(path)
        model.load_state_dict(state["model"])
        evaluations = {}
        for phase in ("dev", "test"):
            evaluations[phase], _ = self.evaluate(data[phase], model)
        atomic_json(self.output / "reevaluation.json", {"checkpoint": str(path), "metrics": evaluations,
                                                       "protocol": PROTOCOL})
        return evaluations
