import argparse
import csv
import glob
import os
from typing import Dict, List, Tuple, Optional

import numpy as np
import matplotlib.pyplot as plt


# -------------------------
# Helpers
# -------------------------
def _to_float(x) -> Optional[float]:
    try:
        return float(x)
    except Exception:
        return None


def _pick_first(row: Dict[str, str], keys: List[str]) -> Optional[str]:
    """Return the first existing non-empty key value from keys, else None."""
    for k in keys:
        if k in row and row[k] not in (None, ""):
            return row[k]
    return None


def _read_csv(path: str) -> List[Dict[str, str]]:
    if not os.path.exists(path):
        return []
    with open(path, "r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _ensure_dir(p: str) -> str:
    os.makedirs(p, exist_ok=True)
    return p


def _seed_dirs(agent_dir: str) -> List[str]:
    return sorted([p for p in glob.glob(os.path.join(agent_dir, "seed_*")) if os.path.isdir(p)])


def _bin_mean(xs: List[float], ys: List[float], step: int = 1000) -> Tuple[np.ndarray, np.ndarray]:
    """
    Bin (xs, ys) into fixed x-grid of size 'step' and take mean per bin.
    Returns grid_x, grid_y (NaN if no data in bin).
    """
    if len(xs) == 0:
        return np.array([], dtype=np.int64), np.array([], dtype=np.float64)

    xs_np = np.asarray(xs, dtype=np.float64)
    ys_np = np.asarray(ys, dtype=np.float64)

    xmax = int(np.nanmax(xs_np))
    grid = np.arange(0, xmax + step, step, dtype=np.int64)
    out = np.full_like(grid, np.nan, dtype=np.float64)

    # bin index per point
    bins = (xs_np // step).astype(np.int64)
    for b in np.unique(bins):
        if b < 0 or b >= len(grid):
            continue
        mask = bins == b
        out[b] = np.nanmean(ys_np[mask])
    return grid, out


def _align_to_grid(grid: np.ndarray, gx: np.ndarray, gy: np.ndarray) -> np.ndarray:
    """Map (gx, gy) onto 'grid' by exact x match. Missing -> NaN."""
    out = np.full_like(grid, np.nan, dtype=np.float64)
    if grid.size == 0 or gx.size == 0:
        return out
    d = {int(x): float(y) for x, y in zip(gx.tolist(), gy.tolist()) if not np.isnan(y)}
    for i, x in enumerate(grid.tolist()):
        if x in d:
            out[i] = d[x]
    return out


# -------------------------
# Readers (robust to column differences)
# -------------------------
def read_episodes(run_dir: str) -> Tuple[np.ndarray, np.ndarray]:
    """
    episodes.csv expected: env_steps, ep_return, ep_len
    returns binned (every 1k) mean episodic return over finished episodes.
    """
    path = os.path.join(run_dir, "episodes.csv")
    rows = _read_csv(path)

    xs, rets = [], []
    for r in rows:
        x = _to_float(r.get("env_steps", ""))
        y = _to_float(r.get("ep_return", ""))
        if x is None or y is None:
            continue
        xs.append(x)
        rets.append(y)

    return _bin_mean(xs, rets, step=1000)


def read_metrics(run_dir: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    metrics.csv expected (flexible):
      - env_steps, actor_loss, critic_loss, entropy
      - optional "kind" column (update/eval); we keep only kind==update
      - env_steps might contain non-numeric (e.g., "eval") -> skipped
    Returns binned (every 1k): actor_loss, critic_loss, entropy
    """
    path = os.path.join(run_dir, "metrics.csv")
    rows = _read_csv(path)

    xs, aL, cL, H = [], [], [], []
    for r in rows:
        if "kind" in r and r["kind"] not in ("update", "", None):
            continue

        x = _to_float(r.get("env_steps", ""))
        if x is None:
            continue

        al = _to_float(r.get("actor_loss", ""))
        cl = _to_float(r.get("critic_loss", ""))
        h = _to_float(r.get("entropy", ""))

        if al is None or cl is None:
            continue

        xs.append(x)
        aL.append(al)
        cL.append(cl)
        H.append(h if h is not None else np.nan)

    gx, aY = _bin_mean(xs, aL, step=1000)
    _, cY = _bin_mean(xs, cL, step=1000)
    _, hY = _bin_mean(xs, H, step=1000)
    return gx, aY, cY, hY


def read_eval(run_dir: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    eval.csv supports both formats:
      A) env_steps, eval_return_mean, eval_return_min, eval_return_max
      B) env_steps, mean_return, min_return, max_return
    Returns sorted arrays: steps, mean, min, max
    """
    path = os.path.join(run_dir, "eval.csv")
    rows = _read_csv(path)

    xs, meanR, minR, maxR = [], [], [], []
    for r in rows:
        x = _to_float(r.get("env_steps", ""))
        if x is None:
            continue

        m = _to_float(_pick_first(r, ["eval_return_mean", "mean_return"]))
        mn = _to_float(_pick_first(r, ["eval_return_min", "min_return"]))
        mx = _to_float(_pick_first(r, ["eval_return_max", "max_return"]))

        if m is None:
            continue
        if mn is None:
            mn = m
        if mx is None:
            mx = m

        xs.append(int(x))
        meanR.append(m)
        minR.append(mn)
        maxR.append(mx)

    if len(xs) == 0:
        return (np.array([], dtype=np.int64),
                np.array([], dtype=np.float64),
                np.array([], dtype=np.float64),
                np.array([], dtype=np.float64))

    order = np.argsort(xs)
    xs = np.asarray(xs, dtype=np.int64)[order]
    meanR = np.asarray(meanR, dtype=np.float64)[order]
    minR = np.asarray(minR, dtype=np.float64)[order]
    maxR = np.asarray(maxR, dtype=np.float64)[order]
    return xs, meanR, minR, maxR


def read_value_trajs(run_dir: str) -> List[Tuple[int, np.ndarray]]:
    """
    value_traj_stepXXXXX.npy saved during eval.
    Returns list of (step, traj_values)
    """
    out = []
    for p in glob.glob(os.path.join(run_dir, "value_traj_step*.npy")):
        name = os.path.basename(p)
        digits = "".join([ch for ch in name if ch.isdigit()])
        if not digits:
            continue
        step = int(digits)
        try:
            arr = np.load(p)
            if arr is None or len(arr) == 0:
                continue
            out.append((step, arr.astype(np.float64)))
        except Exception:
            continue
    out.sort(key=lambda t: t[0])
    return out


# -------------------------
# Plotters
# -------------------------
def plot_seed(seed_dir: str) -> None:
    plots_dir = _ensure_dir(os.path.join(seed_dir, "plots"))

    # training return (episodes)
    gx, gy = read_episodes(seed_dir)
    plt.figure()
    if gx.size:
        plt.plot(gx, gy)
    plt.xlabel("env_steps")
    plt.ylabel("train episodic return (undiscounted)")
    plt.title("Training episodic return (binned / 1k steps)")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, "train_return.png"))
    plt.close()

    # eval return
    ex, em, emin, emax = read_eval(seed_dir)
    plt.figure()
    if ex.size:
        plt.plot(ex, em, label="mean")
        plt.fill_between(ex, emin, emax, alpha=0.2, label="min-max")
        plt.legend()
    plt.xlabel("env_steps")
    plt.ylabel("eval return (greedy, undiscounted)")
    plt.title("Evaluation return")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, "eval_return.png"))
    plt.close()

    # losses
    lx, aL, cL, H = read_metrics(seed_dir)
    plt.figure()
    if lx.size:
        plt.plot(lx, aL, label="actor loss")
        plt.plot(lx, cL, label="critic loss")
        plt.legend()
    plt.xlabel("env_steps")
    plt.ylabel("loss")
    plt.title("Losses (binned / 1k steps)")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, "losses.png"))
    plt.close()

    # entropy
    plt.figure()
    if lx.size and np.isfinite(H).any():
        plt.plot(lx, H)
    plt.xlabel("env_steps")
    plt.ylabel("entropy")
    plt.title("Policy entropy (binned / 1k steps)")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, "entropy.png"))
    plt.close()

    # value traj examples (up to last 5)
    trajs = read_value_trajs(seed_dir)
    plt.figure()
    if len(trajs):
        for step, arr in trajs[-5:]:
            plt.plot(np.arange(len(arr)), arr, label=f"step {step}")
        plt.legend()
    plt.xlabel("t (within episode)")
    plt.ylabel("V(s_t)")
    plt.title("Value trajectory examples (greedy eval)")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, "value_traj_examples.png"))
    plt.close()


def plot_aggregate(agent_dir: str) -> None:
    seed_dirs = _seed_dirs(agent_dir)
    plots_agg = _ensure_dir(os.path.join(agent_dir, "plots_agg"))

    if len(seed_dirs) == 0:
        print(f"No seed dirs found in {agent_dir}")
        return

    # compute a common grid (1k steps) up to max seen
    max_step = 0
    for sd in seed_dirs:
        # from metrics
        for r in _read_csv(os.path.join(sd, "metrics.csv")):
            x = _to_float(r.get("env_steps", ""))
            if x is not None:
                max_step = max(max_step, int(x))
        # from episodes
        for r in _read_csv(os.path.join(sd, "episodes.csv")):
            x = _to_float(r.get("env_steps", ""))
            if x is not None:
                max_step = max(max_step, int(x))
        # from eval
        ex, _, _, _ = read_eval(sd)
        if ex.size:
            max_step = max(max_step, int(ex.max()))

    grid = np.arange(0, max_step + 1000, 1000, dtype=np.int64)

    # ---- train return aggregate ----
    Ys = []
    for sd in seed_dirs:
        gx, gy = read_episodes(sd)
        Ys.append(_align_to_grid(grid, gx, gy))
    Y = np.vstack(Ys)
    mean = np.nanmean(Y, axis=0)
    mn = np.nanmin(Y, axis=0)
    mx = np.nanmax(Y, axis=0)

    plt.figure()
    plt.plot(grid, mean, label="mean")
    plt.fill_between(grid, mn, mx, alpha=0.2, label="min-max")
    plt.xlabel("env_steps")
    plt.ylabel("train episodic return")
    plt.title("Training return aggregate (binned / 1k steps)")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(plots_agg, "train_return_agg.png"))
    plt.close()

    # ---- losses aggregate ----
    A_list, C_list = [], []
    for sd in seed_dirs:
        lx, aL, cL, _ = read_metrics(sd)
        A_list.append(_align_to_grid(grid, lx, aL))
        C_list.append(_align_to_grid(grid, lx, cL))
    A = np.vstack(A_list)
    C = np.vstack(C_list)

    plt.figure()
    plt.plot(grid, np.nanmean(A, axis=0), label="actor loss mean")
    plt.plot(grid, np.nanmean(C, axis=0), label="critic loss mean")
    plt.xlabel("env_steps")
    plt.ylabel("loss")
    plt.title("Losses aggregate (binned / 1k steps)")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(plots_agg, "losses_agg.png"))
    plt.close()

    # ---- eval return aggregate (on union of eval steps) ----
    all_eval_steps = set()
    per_seed_eval = []
    for sd in seed_dirs:
        ex, em, _, _ = read_eval(sd)
        per_seed_eval.append((ex, em))
        for s in ex.tolist():
            all_eval_steps.add(int(s))

    eval_steps = np.array(sorted(all_eval_steps), dtype=np.int64)
    if eval_steps.size:
        M = []
        for ex, em in per_seed_eval:
            d = {int(s): float(v) for s, v in zip(ex.tolist(), em.tolist())}
            row = np.array([d.get(int(s), np.nan) for s in eval_steps], dtype=np.float64)
            M.append(row)
        M = np.vstack(M)

        plt.figure()
        plt.plot(eval_steps, np.nanmean(M, axis=0), label="mean")
        plt.fill_between(eval_steps, np.nanmin(M, axis=0), np.nanmax(M, axis=0), alpha=0.2, label="min-max")
        plt.xlabel("env_steps")
        plt.ylabel("eval return (greedy)")
        plt.title("Evaluation return aggregate")
        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(plots_agg, "eval_return_agg.png"))
        plt.close()

    # ---- value trajectory aggregate: mean V over trajectory per checkpoint ----
    all_v_steps = set()
    per_seed_v = []
    for sd in seed_dirs:
        d = {}
        for step, arr in read_value_trajs(sd):
            d[int(step)] = float(np.mean(arr))
            all_v_steps.add(int(step))
        per_seed_v.append(d)

    v_steps = np.array(sorted(all_v_steps), dtype=np.int64)
    if v_steps.size:
        VM = []
        for d in per_seed_v:
            VM.append(np.array([d.get(int(s), np.nan) for s in v_steps], dtype=np.float64))
        VM = np.vstack(VM)

        plt.figure()
        plt.plot(v_steps, np.nanmean(VM, axis=0), label="mean")
        plt.fill_between(v_steps, np.nanmin(VM, axis=0), np.nanmax(VM, axis=0), alpha=0.2, label="min-max")
        plt.xlabel("env_steps (eval checkpoints)")
        plt.ylabel("mean V(s_t) over one trajectory")
        plt.title("Value function evolution aggregate")
        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(plots_agg, "value_traj_agg.png"))
        plt.close()

    print(f"Saved aggregate plots to: {plots_agg}")


# -------------------------
# CLI
# -------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--agent", type=str, required=True,
                    help="Agent folder under runs/, e.g. Agent1_K1_n1_mask0.9")
    ap.add_argument("--aggregate", action="store_true",
                    help="Generate aggregate plots to runs/<agent>/plots_agg")
    ap.add_argument("--only_seed", type=int, default=None,
                    help="Plot only one seed index, e.g. 0 for seed_0")
    args = ap.parse_args()

    agent_dir = os.path.join("runs", args.agent)
    if not os.path.isdir(agent_dir):
        raise FileNotFoundError(f"Agent dir not found: {agent_dir}")

    seed_dirs = _seed_dirs(agent_dir)
    if len(seed_dirs) == 0:
        print(f"No seed dirs found in {agent_dir}")
        return

    # Per-seed plots
    for sd in seed_dirs:
        if args.only_seed is not None and not sd.endswith(f"seed_{args.only_seed}"):
            continue
        plot_seed(sd)

    # Aggregate
    if args.aggregate:
        plot_aggregate(agent_dir)


if __name__ == "__main__":
    main()
