"""Replay validation-selected checkpoints for the report's fixed reranking arms."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pilot
import numpy as np
import pandas as pd
import torch

from course_itemcf import KEYS, combine, graph, history_scores
from course_main import fingerprint_data, fingerprint_source
from helpers.CourseRunner import CourseRunner, PROTOCOL, atomic_json, filtered_ranks, move_batch
from helpers.CourseSeqReader import CourseDataset, CourseSeqReader
from models.sequential.BSARec import BSARec
from models.sequential.SASRecCE import SASRecCE


SEEDS = (2024, 2025, 2026)
MODELS = {"BSARec": BSARec, "SASRecCE": SASRecCE, "cos16": pilot.Trial}
BASELINE = {
    "dot_itemcf": "dot",
    "cosine_itemcf": "cosine",
    "sasrec_itemcf": "sasrec",
    "fusion": "cosine",
    "fusion_itemcf": "cosine_itemcf",
    "fusion_itemcf_vs_dot_itemcf": "dot_itemcf",
    "fusion_itemcf_vs_fusion": "fusion",
}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def main_results(root, dataset):
    matches = {}
    for path in sorted(root.glob("*/result.json")):
        result = read_json(path)
        if (result.get("dataset") != dataset or result.get("status") != "completed"
                or result.get("kind") != "formal" or result.get("variant") != "main"
                or result.get("model") not in ("BSARec", "SASRecCE")):
            continue
        key = result["model"], result["seed"]
        if key in matches:
            raise ValueError(f"Multiple matching runs for {dataset} {key} in {root}")
        matches[key] = (path.parent, result)
    return matches


def load_model(model_name, seed, entry, corpus, device, expected_data, expected_source, defaults):
    folder, result = entry
    if result.get("status") != "completed" or result.get("protocol") != PROTOCOL:
        raise ValueError(f"Missing completed course result: {folder}")
    if result.get("data_fingerprint") != expected_data or result.get("source_fingerprint") != expected_source:
        raise ValueError(f"Checkpoint data or source fingerprint differs: {folder}")
    config = result["config"]
    required_model = "BSARec" if model_name == "cos16" else model_name
    if (result["seed"] != seed or result["model"] != required_model
            or config["dataset"] != corpus.dataset
            or config["seed"] != seed or config["model"] != required_model
            or (model_name == "cos16" and (result["variant"] != "cos16" or result["test"] is not None))
            or any(config.get(key) != value for key, value in defaults.items() if key != "device")):
        raise ValueError(f"The run does not match the fixed report settings: {folder}")
    args = SimpleNamespace(**config)
    args.device, args.output_dir = device, str(folder)
    args.path, args.sep = str(pilot.ROOT / "data"), "\t"
    args.buffer, args.num_neg, args.test_all = 0, 0, 1
    args.model_path = str(folder / "best.pt")
    runner = CourseRunner(args, config, expected_data, expected_source)
    model = MODELS[model_name](args, corpus).to(device).eval()
    state = runner._load(folder / "best.pt")
    if state["epoch"] != result["best_epoch"]:
        raise ValueError(f"Best-epoch metadata differs: {folder}")
    model.load_state_dict(state["model"])
    return runner, model


def standardize(logits):
    scale, center = torch.std_mean(logits[:, 1:], dim=1, correction=0, keepdim=True)
    return (logits - center) / scale.clamp_min(1e-8)


@torch.inference_mode()
def rank_models(runner, dot_model, cosine_model, sasrec_model, dataset, similarity, popularity):
    rows = []
    for raw in runner.loader(dataset):
        batch = move_batch(raw, runner.device)
        dot = dot_model.score_all(batch)
        cosine = cosine_model.score_all(batch)
        sasrec = sasrec_model.score_all(batch)
        neighborhood = torch.from_numpy(history_scores(
            similarity, raw["history_items"].numpy(), raw["lengths"].numpy(),
        )).to(device=dot.device, dtype=dot.dtype)
        dot_z = standardize(dot)
        fusion = dot_z + .5 * (standardize(cosine) - dot_z)
        scores = {
            "mostpop": popularity.expand_as(dot), "itemcf_only": neighborhood,
            "dot": dot, "dot_itemcf": combine(dot, neighborhood),
            "cosine": cosine, "cosine_itemcf": combine(cosine, neighborhood),
            "sasrec": sasrec, "sasrec_itemcf": combine(sasrec, neighborhood),
            "fusion": fusion, "fusion_itemcf": combine(fusion, neighborhood),
        }
        table = {key: raw[key].numpy() for key in KEYS}
        for arm, logits in scores.items():
            ranks = filtered_ranks(logits.cpu().clone(), raw["target_id"], raw["full_history"])
            table[arm] = ranks.numpy()
        rows.append(pd.DataFrame(table))
    return pd.concat(rows, ignore_index=True)


def rank_values(ranks, k, discount):
    hits = ranks <= k
    return hits / np.log2(ranks + 1) if discount else hits.astype(float)


def paired_ci(values, users):
    counts = np.bincount(users)
    totals = np.bincount(users, weights=values.mean(axis=0))
    generator = np.random.default_rng(1214)
    pools = []
    for start in range(0, 5000, 32):
        draw = generator.integers(len(counts), size=(min(32, 5000 - start), len(counts)))
        pools.extend(totals[draw].sum(axis=1) / counts[draw].sum(axis=1))
    return np.quantile(pools, (.025, .975)).tolist()


def summarize(frames, seeds):
    for frame in frames[1:]:
        pd.testing.assert_frame_equal(frame[KEYS], frames[0][KEYS])
    _, users = np.unique(frames[0].user_id, return_inverse=True)
    counts = np.bincount(users)
    arms = {arm: np.stack([frame[arm].to_numpy() for frame in frames])
            for arm in frames[0] if arm not in KEYS}
    metrics = {}
    for arm, values in arms.items():
        metrics[arm] = {}
        for k in (5, 10, 20):
            for name, discount in (("HR", False), ("NDCG", True)):
                event = rank_values(values, k, discount)
                by_seed = event.mean(axis=1)
                user_means = [(np.bincount(users, weights=row) / counts).mean() for row in event]
                metrics[arm][f"{name}@{k}"] = {
                    "interaction_mean": float(by_seed.mean()),
                    "std_over_seeds": float(by_seed.std()),
                    "user_mean": float(np.mean(user_means)),
                    "by_seed": dict(zip(map(str, seeds), by_seed.tolist(), strict=True)),
                }
    paired = {}
    for label, prior in BASELINE.items():
        arm = label.split("_vs_", 1)[0]
        delta = rank_values(arms[arm], 10, True) - rank_values(arms[prior], 10, True)
        change = delta.mean(axis=1)
        paired[label] = {
            "reference": prior, "mean_delta": float(change.mean()),
            "by_seed": dict(zip(map(str, seeds), change.tolist(), strict=True)),
            "seed_wins": int((change > 0).sum()),
            "ci95": paired_ci(delta, users) if len(seeds) == 3 else None,
        }
    return {"targets": len(users), "users": len(counts), "metrics": metrics, "paired_ndcg10": paired}


def evaluate(args):
    project = pilot.ROOT
    data_args = pilot.SETS[args.dataset]
    dataset_name = data_args[0]
    _, cosine_data = pilot.get_data(*data_args)
    base_data = fingerprint_data(project / "data" / dataset_name)
    source = fingerprint_source()
    cosine_source = hashlib.sha256(source.encode() + Path(pilot.__file__).read_bytes()).hexdigest()
    defaults = read_json(project / "configs/main.json")["defaults"]
    corpus = CourseSeqReader(SimpleNamespace(path=str(project / "data"), dataset=dataset_name, sep="\t"))
    dataset = CourseDataset(corpus, args.phase, defaults["history_max"])
    paths = main_results(project / "runs/main", dataset_name)
    used = [(model, seed) for seed in args.seeds for model in ("BSARec", "SASRecCE")]
    if missing := [key for key in used if key not in paths]:
        raise ValueError(f"Run the main suite first; missing {dataset_name}: {missing}")
    cosine_paths = {seed: pilot.OUT / args.dataset / "cos16" / f"s{seed}" for seed in args.seeds}
    for folder in cosine_paths.values():
        if not (folder / "result.json").is_file():
            raise ValueError(f"Train cosine checkpoints first; missing {folder}")

    counts = np.bincount(corpus.data_df["train"].item_id, minlength=corpus.n_items)
    popularity = torch.as_tensor(counts, dtype=torch.float32, device=args.device)
    similarity = graph(corpus.data_df["train"], corpus.n_items)
    output = Path(args.output_dir).resolve() / args.dataset / args.phase
    output.mkdir(parents=True, exist_ok=True)
    frames = []
    for seed in args.seeds:
        runner, dot = load_model("BSARec", seed, paths["BSARec", seed], corpus, args.device,
                                 base_data, source, defaults)
        _, sasrec = load_model("SASRecCE", seed, paths["SASRecCE", seed], corpus, args.device,
                               base_data, source, defaults)
        folder = cosine_paths[seed]
        _, cosine = load_model("cos16", seed, (folder, read_json(folder / "result.json")), corpus,
                               args.device, cosine_data, cosine_source, defaults)
        frame = rank_models(runner, dot, cosine, sasrec, dataset, similarity, popularity)
        frames.append(frame)
        rank_file = output / f"s{seed}_ranks.csv"
        draft = rank_file.with_suffix(".csv.tmp")
        frame.to_csv(draft, index=False)
        draft.replace(rank_file)
        print(f"{dataset_name} {args.phase} seed {seed}: {len(frame)} targets", flush=True)
    summary = summarize(frames, args.seeds)
    summary.update(dataset=dataset_name, split=args.phase, seeds=args.seeds, device=args.device,
                   data_fingerprint=base_data, protocol=PROTOCOL, complete=tuple(args.seeds) == SEEDS)
    atomic_json(output / "summary.json", summary)
    print(output / "summary.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=tuple(pilot.SETS), required=True)
    parser.add_argument("--phase", choices=("dev", "test"), default="test")
    parser.add_argument("--seeds", choices=SEEDS, type=int, nargs="+", default=SEEDS)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--output-dir", default="runs/course_improvements")
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("seeds must be unique")
    args.seeds = sorted(args.seeds)
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA unavailable; use --device cpu or install a CUDA PyTorch build")
    torch.set_num_threads(4)
    evaluate(args)


if __name__ == "__main__":
    main()
