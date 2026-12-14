"""Safe, event-indexed sequential data for the course reproduction.

Only the three interaction columns are read. In particular, the upstream
``neg_items`` strings are never evaluated or used in full-catalog evaluation.
"""
from pathlib import Path
import logging

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from helpers.SeqReader import SeqReader


PHASES = ("train", "dev", "test")
INTERACTION_COLUMNS = ("user_id", "item_id", "time")


class CourseSeqReader(SeqReader):
    """Retain ReChorus reader attributes while assigning each event one position."""

    def __init__(self, args):
        if not hasattr(args, "sep"):
            args.sep = "\t"
        super().__init__(args)

    def _read_data(self):
        self.data_df = {}
        for split_order, phase in enumerate(PHASES):
            path = Path(self.prefix) / self.dataset / (phase + ".csv")
            try:
                frame = pd.read_csv(path, sep=self.sep, usecols=list(INTERACTION_COLUMNS))
            except (ValueError, pd.errors.EmptyDataError) as exc:
                raise ValueError(f"Invalid interaction file {path}: {exc}") from exc
            frame = frame[list(INTERACTION_COLUMNS)].copy()
            if frame.empty:
                raise ValueError(f"The {phase} split is empty: {path}")
            for column in INTERACTION_COLUMNS:
                values = pd.to_numeric(frame[column], errors="coerce")
                numeric = values.to_numpy(dtype=np.float64)
                if not np.isfinite(numeric).all():
                    raise ValueError(f"{path}: {column} must contain finite numeric values")
                if column in ("user_id", "item_id"):
                    if (numeric < 1).any() or (numeric != np.floor(numeric)).any():
                        raise ValueError(f"{path}: {column} must contain positive integer IDs; 0 is padding")
                    if (numeric >= np.iinfo(np.int64).max).any():
                        raise ValueError(f"{path}: {column} exceeds int64 ID range")
                    frame[column] = values.astype(np.int64)
                else:
                    if (numeric < 0).any():
                        raise ValueError(f"{path}: timestamps must be nonnegative")
                    frame[column] = values
            frame["_phase"] = phase
            frame["_split_order"] = split_order
            frame["_row"] = np.arange(len(frame), dtype=np.int64)
            self.data_df[phase] = frame
        self.all_df = pd.concat(self.data_df.values(), ignore_index=True)
        self.n_users = int(self.all_df.user_id.max()) + 1
        self.n_items = int(self.all_df.item_id.max()) + 1
        if self.all_df.item_id.nunique() != self.n_items - 1:
            raise ValueError("Item IDs must be contiguous from 1; remap IDs before full-catalog evaluation")
        # A later split may share a timestamp with an earlier one, but may not
        # precede it for the same user. Equal timestamps use the declared split order.
        previous_max = {}
        for phase in PHASES:
            limits = self.data_df[phase].groupby("user_id")["time"].agg(["min", "max"])
            for uid, earliest, latest in limits.itertuples(index=True, name=None):
                if uid in previous_max and earliest < previous_max[uid]:
                    raise ValueError(f"Chronological split violation for user {uid} in {phase}")
                previous_max[uid] = latest
        logging.info("Course data: %d users, %d items, %d events", self.n_users - 1,
                     self.n_items - 1, len(self.all_df))

    def _append_his_info(self):
        ordered = self.all_df.sort_values(
            ["time", "_split_order", "_row"], kind="mergesort"
        ).copy()
        self.user_his = {}
        positions = np.empty(len(ordered), dtype=np.int64)
        for offset, (uid, iid, timestamp) in enumerate(
            ordered[list(INTERACTION_COLUMNS)].itertuples(index=False, name=None)
        ):
            history = self.user_his.setdefault(int(uid), [])
            positions[offset] = len(history)
            history.append((int(iid), timestamp))
        ordered["position"] = positions
        self.all_df = ordered.reset_index(drop=True)
        self.user_his_items = {
            uid: np.asarray([event[0] for event in history], dtype=np.int64)
            for uid, history in self.user_his.items()
        }
        self.split_statistics = {}
        for phase in PHASES:
            frame = ordered.loc[ordered._phase == phase].reset_index(drop=True)
            self.data_df[phase] = frame
            count = int((frame.position == 0).sum())
            self.split_statistics[phase] = {
                "interactions": len(frame), "users": int(frame.user_id.nunique()),
                "items": int(frame.item_id.nunique()), "filtered_no_history": count,
                "usable_examples": len(frame) - count,
            }


class CourseDataset(Dataset):
    """One next-item target, fixed right-padded input, and causal evaluation history."""

    def __init__(self, corpus, phase, history_max, max_examples=0):
        if phase not in PHASES:
            raise ValueError(f"Unknown phase: {phase}")
        if history_max < 1:
            raise ValueError("history_max must be at least 1")
        if max_examples < 0:
            raise ValueError("max_examples must be nonnegative")
        self.corpus, self.phase, self.history_max = corpus, phase, int(history_max)
        frame = corpus.data_df[phase]
        self.total_examples = len(frame)
        self.filtered_count = int((frame.position == 0).sum())
        valid = frame.loc[frame.position > 0].copy()
        if max_examples:
            valid = valid.iloc[:max_examples]
        self.data = valid[["user_id", "item_id", "position"]].to_numpy(dtype=np.int64)
        self.original_indices = valid.index.to_numpy(dtype=np.int64)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        uid, target, position = map(int, self.data[index])
        full_history = self.corpus.user_his_items[uid][:position]
        recent = full_history[-self.history_max:]
        padded = np.zeros(self.history_max, dtype=np.int64)
        padded[:len(recent)] = recent
        return {
            "history_items": padded,
            "lengths": len(recent),
            "target_id": target,
            "user_id": uid,
            "position": position,
            "index": int(self.original_indices[index]),
            "full_history": full_history.tolist() if self.phase != "train" else [],
        }

    def collate_batch(self, examples):
        if not examples:
            raise ValueError("Cannot collate an empty batch")
        batch = {
            "history_items": torch.from_numpy(np.stack([row["history_items"] for row in examples])),
            "full_history": [row["full_history"] for row in examples],
            "batch_size": len(examples),
            "phase": self.phase,
        }
        for key in ("lengths", "target_id", "user_id", "position", "index"):
            batch[key] = torch.tensor([row[key] for row in examples], dtype=torch.long)
        return batch
