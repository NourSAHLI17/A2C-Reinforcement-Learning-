import os
import csv
import random
import numpy as np
import torch


def set_seed_everywhere(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class CSVLogger:
    def __init__(self, run_dir: str):
        self.run_dir = run_dir
        self.metrics_path = os.path.join(run_dir, "metrics.csv")
        self.eval_path = os.path.join(run_dir, "eval.csv")
        self.episodes_path = os.path.join(run_dir, "episodes.csv")

        if not os.path.exists(self.metrics_path):
            with open(self.metrics_path, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=[
                    "kind", "env_steps", "wall_s", "actor_loss", "critic_loss", "entropy"
                ])
                w.writeheader()

        if not os.path.exists(self.eval_path):
            with open(self.eval_path, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=[
                    "kind", "env_steps", "mean_return", "min_return", "max_return"
                ])
                w.writeheader()

        if not os.path.exists(self.episodes_path):
            with open(self.episodes_path, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=[
                    "env_steps", "ep_return", "ep_len"
                ])
                w.writeheader()

    def log_update(self, **row):
        row = {"kind": "update", **row}
        with open(self.metrics_path, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=[
                "kind", "env_steps", "wall_s", "actor_loss", "critic_loss", "entropy"
            ])
            w.writerow(row)

    def log_eval(self, **row):
        row = {"kind": "eval", **row}
        with open(self.eval_path, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=[
                "kind", "env_steps", "mean_return", "min_return", "max_return"
            ])
            w.writerow(row)

    def log_episode(self, env_steps: int, ep_return: float, ep_len: int):
        with open(self.episodes_path, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["env_steps", "ep_return", "ep_len"])
            w.writerow({"env_steps": env_steps, "ep_return": ep_return, "ep_len": ep_len})
