"""Opt-in, train/dev-only BSARec trials. No model runs by default."""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import random
import sys
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT/"src"))

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from course_main import parser as course_parser, fingerprint_source, validate
from helpers.CourseRunner import CourseRunner, atomic_json, identity
from helpers.CourseSeqReader import CourseDataset
from models.sequential.BSARec import BSARec, right_to_left_padding

# Fixed catalog sizes from the course protocol, including IDs absent in train.
SETS = {"grocery": ("Grocery_and_Gourmet_Food", 8713, 107211, 14681),
        "ml": ("MovieLens_1M", 3125, 562699, 2589)}
ARMS = ("base", "reflect", "gap", "both", "spectrum", "time_l1", "cos16", "c9")
OUT = ROOT/"runs"/"improve_dev_1212"


def get_data(dataset, item_count, ntrain, ndev):
    frames, digest = [], hashlib.sha256()
    for priority, phase in enumerate(("train", "dev")):
        f = ROOT/"data"/dataset/(phase+".csv")
        digest.update(phase.encode())
        digest.update(f.read_bytes())
        df = pd.read_csv(f, sep="\t", usecols=["user_id", "item_id", "time"])
        if (df.isna().any().any() or not df.item_id.between(1, item_count).all()
                or not np.isfinite(df.time).all() or not (df.user_id > 0).all()):
            raise ValueError(f"Invalid course data in {f}")
        frames.append(df.assign(split=priority, row=np.arange(len(df))))
    events = pd.concat(frames, ignore_index=True).sort_values(
        ["time", "split", "row"], ignore_index=True)
    by_user = events.groupby("user_id", sort=False)
    if by_user["split"].diff().lt(0).any():
        raise ValueError("dev before train")
    events["position"] = by_user.cumcount()
    # Use float64 before subtracting Unix times. No interval to the target.
    seconds = events.time.astype("float64").groupby(events.user_id).diff().fillna(0)
    train_positive = seconds[(events.split == 0) & (seconds > 0)]
    scale = float(train_positive.median())
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("No positive train gaps")
    events["gap"] = np.log1p(seconds / scale).astype("float32")
    corpus = SimpleNamespace(
        n_users=int(events.user_id.max())+1, n_items=item_count+1,
        data_df={name: events[events.split == i].reset_index(drop=True)
                 for i, name in enumerate(("train","dev"))},
        user_his_items={}, gaps={}, scale=scale)
    for uid, frame in events.groupby("user_id", sort=False):
        corpus.user_his_items[int(uid)] = frame.item_id.to_numpy(dtype=np.int64)
        corpus.gaps[int(uid)] = frame.gap.to_numpy(dtype=np.float32)
    for phase, expected in (("train", ntrain), ("dev", ndev)):
        if int((corpus.data_df[phase].position > 0).sum()) != expected:
            raise ValueError(f"Unexpected number of {phase} examples, check the course split")
    return corpus, digest.hexdigest()


class GapDataset(CourseDataset):
    def __getitem__(self, index):
        row = super().__getitem__(index)
        end, n = row["position"], row["lengths"]
        feature = np.zeros(self.history_max, dtype=np.float32)
        # Right-align real gaps with the model's left-padded item IDs. Skip
        # even the first visible item's gap to a possible out-of-window item.
        if n > 1:
            feature[-n+1:] = self.corpus.gaps[row["user_id"]][end-n+1:end]
        row["gap"] = feature
        return row

    def collate_batch(self, rows):
        batch = super().collate_batch(rows)
        batch["gap"] = torch.from_numpy(np.stack([x["gap"] for x in rows]))
        return batch


def reflect_history(items, lengths):
    """Right-padded input -> left-extended IDs, equivalent to numpy reflect."""
    n = lengths[:, None]
    positions = torch.arange(items.shape[1], device=items.device)[None, :]
    offset = positions - (items.shape[1] - n)
    period = (2*(n-1)).clamp_min(1)
    phase = offset.remainder(period)
    return items.gather(1, torch.minimum(phase, period-phase))


class Trial(BSARec):
    def __init__(self, args, corpus):
        super().__init__(args, corpus)
        self.arm = args.variant
        if self.arm in ("gap", "both"):
            self.gap_weight = torch.nn.Parameter(torch.zeros(self.emb_size))

    def encode_layers(self, batch):
        if self.arm not in ("gap", "both", "reflect"):
            return super().encode_layers(batch)
        ids, n = batch["history_items"], batch["lengths"]
        if self.arm in ("both", "reflect"):
            ids = reflect_history(ids, n)
        else:
            ids = right_to_left_padding(ids, n, self.history_max)
        positions = torch.arange(self.history_max, device=ids.device)
        x = self.i_embeddings(ids) + self.p_embeddings(positions)
        if self.arm in ("both", "gap"):
            # No synthetic timestamps on reflected positions.
            x = x + batch["gap"].unsqueeze(-1)*self.gap_weight
        h = self.embedding_dropout(self.embedding_norm(x))
        causal = torch.ones((self.history_max,self.history_max), dtype=torch.bool,
                            device=ids.device).tril()
        allowed = causal[None,None,:,:] & (ids > 0)[:,None,None,:]
        mask = (~allowed).to(h.dtype) * -10000.0
        layers = [h]
        for block in self.blocks:
            h = block(h, mask)
            layers.append(h)
        return layers

    def score_all(self, batch):
        if self.arm != "cos16":
            return super().score_all(batch)
        h = F.normalize(self.encode(batch), dim=-1)
        w = F.normalize(self.i_embeddings.weight, dim=-1)
        return 16.0 * (h @ w.T)

    def training_loss(self, batch):
        y = batch["target_id"] - 1
        if self.arm not in ("spectrum", "time_l1"):
            return F.cross_entropy(self.score_all(batch)[:,1:], y)
        layers = self.encode_layers(batch)
        logits = layers[-1][:,-1,:] @ self.i_embeddings.weight.T
        # Mask invalid positions before either regularizer. Both sides receive
        # gradients. This is a local adaptation of FreqRec's training loss.
        pos = torch.arange(self.history_max, device=y.device)[None,:]
        valid = pos >= self.history_max - batch["lengths"][:,None]
        diff = (layers[-1] - layers[0])*valid.unsqueeze(-1)
        if self.arm == "spectrum":
            freq = torch.fft.fft(diff, dim=1, norm="ortho")
            aux = (freq.real.abs()+freq.imag.abs()).mean()
        else:
            aux = diff.abs().mean()
        return F.cross_entropy(logits[:,1:], y) + 0.05*aux


def arguments(cli, arm, seed, scale):
    output = OUT/cli.dataset/arm/f"s{seed}"
    parser = course_parser()
    args = parser.parse_args(["--dataset", SETS[cli.dataset][0], "--output-dir", str(output),
                             "--kind", "tuning", "--selection-only", "--variant", arm,
                             "--seed", str(seed), "--device", cli.device,
                             "--c", "9" if arm == "c9" else "5"])
    validate(args, parser)
    defaults = json.loads((ROOT/"configs/main.json").read_text("utf-8"))["defaults"]
    for name, val in defaults.items():
        if name not in ("device", "c") and getattr(args, name) != val:
            raise RuntimeError(f"Unexpected course default for {name}")
    args.time_scale_seconds = scale
    args.data_dir = str(ROOT/"data")
    args.model_path = str(output/"best.pt")
    args.buffer, args.num_neg, args.test_all = 0, 0, 1
    return args, output


def run_one(cli, arm, seed, corpus, data_sha, code_sha):
    args, folder = arguments(cli, arm, seed, corpus.scale)
    config = vars(args).copy()
    result_path = folder/"result.json"
    if result_path.exists():
        old = json.loads(result_path.read_text("utf-8"))
        if (old["status"] == "completed" and old["test"] is None
                and old["data_fingerprint"] == data_sha and old["source_fingerprint"] == code_sha
                and identity(old["config"]) == identity(config)
                and old["config"]["device"] == args.device
                and (folder/"validation_ranks.csv").is_file()):
            print("Already completed:", folder)
            return old
        raise RuntimeError(f"Existing results differ, keep them and choose a fresh folder: {folder}")
    if folder.exists() and any(folder.iterdir()):
        if not cli.resume or not all((folder/n).is_file() for n in ("best.pt","last.pt")):
            raise RuntimeError(f"Non-empty {folder}. Use --resume for your own interrupted run or move it aside.")
        args.resume = True
    folder.mkdir(exist_ok=True, parents=True)
    logging.basicConfig(level=logging.INFO, force=True,
        handlers=[logging.FileHandler(folder/"run.log", encoding="utf-8"),logging.StreamHandler()])
    torch.set_num_threads(args.num_threads)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if args.device == "cuda":
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    cls = GapDataset if arm in ("gap", "both") else CourseDataset
    datasets = {phase: cls(corpus, phase, args.history_max) for phase in ("train","dev")}
    model = (BSARec if arm == "base" else Trial)(args, corpus).to(args.device)
    runner = CourseRunner(args, config, data_sha, code_sha)
    if not args.resume:
        atomic_json(folder/"config.json", config)
        atomic_json(folder/"environment.json", {"python": sys.version, "torch": torch.__version__,
            "numpy": np.__version__, "pandas": pd.__version__, "device": args.device,
            "gpu": torch.cuda.get_device_name() if args.device=="cuda" else None,
            "data_fingerprint":data_sha, "source_fingerprint":code_sha})
    print(f"{args.dataset}  {arm}  seed={seed}  {folder}", flush=True)
    assert args.selection_only and set(datasets)=={"train","dev"}
    return runner.train(datasets, model)


def self_check():
    # Synthetic preprocessing checks only. No course files, model or optimization.
    for width in [1,2,5,50]:
        n = torch.arange(1, width+1)
        x = torch.arange(1,width+1).expand(width,-1).clone()
        x[x>n[:,None]] = 0
        expected = np.stack([np.pad(np.arange(1,i+1),(width-i,0),mode="reflect")
                             for i in range(1,width+1)])
        np.testing.assert_array_equal(reflect_history(x,n).numpy(), expected)
    toy = SimpleNamespace(data_df={"dev":pd.DataFrame({"user_id":[1,1], "position":[1,4],
                                                       "item_id":[2,5]})},
                          user_his_items={1:np.arange(1,6)}, gaps={1:np.array([0,2,0,4,9])})
    ds = GapDataset(toy,"dev",3)
    b = ds.collate_batch([ds[0],ds[1]])
    assert b["gap"].tolist()==[[0,0,0],[0,0,4]]
    assert b["full_history"]==[[1],[1,2,3,4]]
    assert reflect_history(b["history_items"],b["lengths"]).tolist()==[[1,1,1],[2,3,4]]
    for name in SETS:
        for arm in ARMS:
            args, _ = arguments(SimpleNamespace(dataset=name,device="cpu"), arm, 2024, 1.0)
            assert args.selection_only and args.kind=="tuning" and args.variant==arm
    print("OK: synthetic prefix alignment, reflection, length 1, full windows and CLI defaults.")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", choices=SETS, default="grocery")
    ap.add_argument("--arms", nargs="+", choices=ARMS, default=["base","reflect"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[2024])
    ap.add_argument("--device", choices=["cuda","cpu"], default="cuda")
    ap.add_argument("--resume",action="store_true")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--check",action="store_true",help="Synthetic preprocessing checks only")
    mode.add_argument("--run",action="store_true",help="Explicitly start train/dev runs")
    cli = ap.parse_args()
    if cli.check:
        self_check()
        return
    if not cli.run:
        ap.print_help()
        return
    if len(set(cli.arms))!=len(cli.arms) or len(set(cli.seeds))!=len(cli.seeds):
        ap.error("Do not repeat arms or seeds.")
    if cli.device=="cuda" and not torch.cuda.is_available():
        ap.error("CUDA unavailable. Check the project environment.")
    corpus, data_sha = get_data(*SETS[cli.dataset])
    code_sha = hashlib.sha256(fingerprint_source().encode()+Path(__file__).read_bytes()).hexdigest()
    rows = []
    for seed in cli.seeds:
        for arm in cli.arms:
            r = run_one(cli, arm, seed, corpus, data_sha, code_sha)
            rows.append({"arm":arm, "seed":seed, "best_epoch":r["best_epoch"],
                         **r["best_validation"], "train_s":r["training_seconds"]})
    summary = pd.DataFrame(rows)
    print(summary[["arm","seed","best_epoch","NDCG@10","HR@10","train_s"]].to_string(index=False))
    if "base" in cli.arms:
        for metric in ["NDCG@10","HR@10"]:
            m = summary.pivot(index="seed",columns="arm",values=metric)
            delta = m.sub(m["base"], axis=0)
            print(metric, "paired deltas vs base")
            print(delta.to_string())
            print("mean", delta.mean().to_dict())
            if {"gap","reflect","both"} <= set(cli.arms):
                print("interaction by seed", (delta["both"]-delta["gap"]-delta["reflect"]).to_dict())
    dest = OUT/cli.dataset/("summary_"+"-".join(cli.arms)+"_"+"-".join(map(str,cli.seeds))+".csv")
    summary.to_csv(dest,index=False)
    print(dest)


if __name__ == "__main__":
    main()

