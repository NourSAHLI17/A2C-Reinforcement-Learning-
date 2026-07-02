import argparse
import os
import time
import csv
from dataclasses import dataclass
from typing import List, Tuple

import numpy as np
import gymnasium as gym
import torch
import torch.nn as nn
import torch.optim as optim

from .models import ActorNet, CriticNet
from .plot import plot_seed


# -------------------------
# Logging
# -------------------------
@dataclass
class CSVWriters:
    metrics_f: any
    metrics_w: csv.DictWriter
    episodes_f: any
    episodes_w: csv.DictWriter
    eval_f: any
    eval_w: csv.DictWriter

    def close(self):
        try:
            self.metrics_f.close()
        except Exception:
            pass
        try:
            self.episodes_f.close()
        except Exception:
            pass
        try:
            self.eval_f.close()
        except Exception:
            pass


def make_writers(run_dir: str) -> CSVWriters:
    os.makedirs(run_dir, exist_ok=True)
    os.makedirs(os.path.join(run_dir, "plots"), exist_ok=True)

    metrics_path = os.path.join(run_dir, "metrics.csv")
    episodes_path = os.path.join(run_dir, "episodes.csv")
    eval_path = os.path.join(run_dir, "eval.csv")

    metrics_f = open(metrics_path, "w", newline="", encoding="utf-8")
    episodes_f = open(episodes_path, "w", newline="", encoding="utf-8")
    eval_f = open(eval_path, "w", newline="", encoding="utf-8")

    metrics_w = csv.DictWriter(metrics_f, fieldnames=[
        "env_steps", "wall_s", "actor_loss", "critic_loss", "entropy"
    ])
    episodes_w = csv.DictWriter(episodes_f, fieldnames=[
        "env_steps", "ep_return", "ep_len"
    ])
    eval_w = csv.DictWriter(eval_f, fieldnames=[
        "env_steps", "wall_s", "eval_return_mean", "eval_return_min", "eval_return_max"
    ])

    metrics_w.writeheader()
    episodes_w.writeheader()
    eval_w.writeheader()

    metrics_f.flush()
    episodes_f.flush()
    eval_f.flush()

    return CSVWriters(metrics_f, metrics_w, episodes_f, episodes_w, eval_f, eval_w)


# -------------------------
# Utils
# -------------------------
def set_seed(seed: int):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def build_vec_env(K: int, seed: int):
    def make_env(i: int):
        def _thunk():
            env = gym.make("CartPole-v1")
            env.reset(seed=seed + i)
            return env
        return _thunk

    return gym.vector.SyncVectorEnv([make_env(i) for i in range(K)])


@torch.no_grad()
def greedy_eval(actor: nn.Module,
                critic: nn.Module,
                device: torch.device,
                num_episodes: int = 10,
                seed: int = 0) -> Tuple[float, float, float, np.ndarray]:
    """
    Greedy evaluation without vector env (avoids reset_done issues).
    Also returns one value-trajectory (critic values along one episode).
    """
    env = gym.make("CartPole-v1")
    env.reset(seed=seed + 12345)

    returns: List[float] = []

    # value trajectory from 1 full greedy episode
    obs, _ = env.reset()
    done = False
    traj_vals = []

    while not done:
        obs_t = torch.tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
        logits = actor(obs_t)
        action = torch.argmax(logits, dim=-1).item()
        v = critic(obs_t).squeeze(-1).item()
        traj_vals.append(v)

        obs, r, terminated, truncated, _ = env.step(action)
        done = bool(terminated or truncated)

    # now do num_episodes greedy returns
    for ep in range(num_episodes):
        obs, _ = env.reset(seed=seed + 20000 + ep)
        done = False
        ep_ret = 0.0
        while not done:
            obs_t = torch.tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
            logits = actor(obs_t)
            action = torch.argmax(logits, dim=-1).item()
            obs, r, terminated, truncated, _ = env.step(action)
            ep_ret += float(r)
            done = bool(terminated or truncated)
        returns.append(ep_ret)

    env.close()

    mean_r = float(np.mean(returns)) if returns else 0.0
    min_r = float(np.min(returns)) if returns else 0.0
    max_r = float(np.max(returns)) if returns else 0.0
    return mean_r, min_r, max_r, np.asarray(traj_vals, dtype=np.float64)


# -------------------------
# A2C update (K x n)
# -------------------------
def rollout_and_update(venv,
                       actor: nn.Module,
                       critic: nn.Module,
                       actor_opt: optim.Optimizer,
                       critic_opt: optim.Optimizer,
                       device: torch.device,
                       gamma: float,
                       n: int,
                       reward_mask_p: float,
                       running_ep_ret: np.ndarray,
                       running_ep_len: np.ndarray,
                       env_steps_before: int) -> Tuple[float, float, float, List[Tuple[float, int]]]:
    """
    Collect n steps from K envs, do one A2C update (n-step returns with correct truncation bootstrapping),
    and return (actor_loss, critic_loss, entropy, finished_eps).
    finished_eps: list of (true_return, length) for any episodes ended during this rollout.
    """
    K = venv.num_envs
    finished_eps: List[Tuple[float, int]] = []

    obs = venv._observations  # may be None on first call
    if obs is None:
        obs, _ = venv.reset()

    obs_buf = []
    act_buf = []
    logp_buf = []
    val_buf = []
    rew_buf = []
    term_buf = []   # terminated flags only (for bootstrapping)
    trunc_buf = []  # truncated flags (for logging only)

    entropy_accum = []

    for t in range(n):
        obs_t = torch.tensor(obs, dtype=torch.float32, device=device)
        logits = actor(obs_t)
        dist = torch.distributions.Categorical(logits=logits)
        acts = dist.sample()
        logp = dist.log_prob(acts)
        ent = dist.entropy()

        values = critic(obs_t).squeeze(-1)

        next_obs, rewards, terminated, truncated, infos = venv.step(acts.cpu().numpy())

        # True episodic logging uses TRUE rewards (do not mask for logging)
        running_ep_ret += rewards
        running_ep_len += 1

        done = np.logical_or(terminated, truncated)
        for i in range(K):
            if done[i]:
                finished_eps.append((float(running_ep_ret[i]), int(running_ep_len[i])))
                running_ep_ret[i] = 0.0
                running_ep_len[i] = 0

                # manual reset env i (SyncVectorEnv has no reset_done)
                o_i, _ = venv.envs[i].reset()
                next_obs[i] = o_i

        # mask rewards ONLY for learning (as required)
        if reward_mask_p > 0.0:
            mask = (np.random.rand(K) >= reward_mask_p).astype(np.float32)
            learn_rewards = rewards.astype(np.float32) * mask
        else:
            learn_rewards = rewards.astype(np.float32)

        obs_buf.append(obs_t)                 # [K,4]
        act_buf.append(acts)                  # [K]
        logp_buf.append(logp)                 # [K]
        val_buf.append(values)                # [K]
        rew_buf.append(torch.tensor(learn_rewards, dtype=torch.float32, device=device))  # [K]
        term_buf.append(torch.tensor(terminated.astype(np.float32), device=device))      # [K]
        trunc_buf.append(torch.tensor(truncated.astype(np.float32), device=device))     # [K]
        entropy_accum.append(ent.mean().item())

        obs = next_obs

    # bootstrap value for last obs
    with torch.no_grad():
        last_obs_t = torch.tensor(obs, dtype=torch.float32, device=device)
        last_v = critic(last_obs_t).squeeze(-1)  # [K]

    # Compute n-step returns backward with correct truncation handling:
    # - terminated => bootstrap 0 (terminal)
    # - truncated  => bootstrap allowed (treat as non-terminal)
    returns = [None] * n
    R = last_v.clone()
    for t in reversed(range(n)):
        terminated_t = term_buf[t]  # 1 if terminated else 0
        R = rew_buf[t] + gamma * R * (1.0 - terminated_t)
        returns[t] = R

    returns_t = torch.stack(returns, dim=0)      # [n,K]
    values_t = torch.stack(val_buf, dim=0)       # [n,K]
    logp_t = torch.stack(logp_buf, dim=0)        # [n,K]

    adv = returns_t - values_t                   # [n,K]

    actor_loss = -(logp_t * adv.detach()).mean()
    critic_loss = 0.5 * (adv ** 2).mean()
    entropy = float(np.mean(entropy_accum)) if entropy_accum else 0.0

    actor_opt.zero_grad(set_to_none=True)
    actor_loss.backward()
    actor_opt.step()

    critic_opt.zero_grad(set_to_none=True)
    critic_loss.backward()
    critic_opt.step()

    return float(actor_loss.item()), float(critic_loss.item()), entropy, finished_eps


# -------------------------
# Main
# -------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--agent", type=str, required=True)
    ap.add_argument("--seed", type=int, required=True)

    ap.add_argument("--K", type=int, default=1)
    ap.add_argument("--n", type=int, default=1)
    ap.add_argument("--reward_mask_p", type=float, default=0.0)

    # you asked to reduce steps to 50k for all agents:
    ap.add_argument("--total_steps", type=int, default=50000)
    ap.add_argument("--eval_every_steps", type=int, default=10000)
    ap.add_argument("--log_every_steps", type=int, default=1000)

    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--actor_lr", type=float, default=1e-5)
    ap.add_argument("--critic_lr", type=float, default=1e-3)
    ap.add_argument("--hidden", type=int, default=64)

    args = ap.parse_args()

    set_seed(args.seed)
    device = torch.device("cpu")

    run_dir = os.path.join("runs", args.agent, f"seed_{args.seed}")
    writers = make_writers(run_dir)

    venv = build_vec_env(args.K, args.seed)
    obs, _ = venv.reset()
    # store obs into SyncVectorEnv internal for our helper access
    venv._observations = obs

    actor = ActorNet(obs_dim=4, act_dim=2, hidden=args.hidden).to(device)
    critic = CriticNet(obs_dim=4, hidden=args.hidden).to(device)

    actor_opt = optim.Adam(actor.parameters(), lr=args.actor_lr)
    critic_opt = optim.Adam(critic.parameters(), lr=args.critic_lr)

    # per-env episode trackers (true rewards)
    running_ep_ret = np.zeros(args.K, dtype=np.float64)
    running_ep_len = np.zeros(args.K, dtype=np.int64)

    env_steps = 0
    t0 = time.time()

    while env_steps < args.total_steps:
        aL, cL, H, finished_eps = rollout_and_update(
            venv=venv,
            actor=actor,
            critic=critic,
            actor_opt=actor_opt,
            critic_opt=critic_opt,
            device=device,
            gamma=args.gamma,
            n=args.n,
            reward_mask_p=args.reward_mask_p,
            running_ep_ret=running_ep_ret,
            running_ep_len=running_ep_len,
            env_steps_before=env_steps,
        )

        env_steps += args.K * args.n
        wall_s = time.time() - t0

        # log finished episodes immediately (required by project)
        for (ret, length) in finished_eps:
            writers.episodes_w.writerow({
                "env_steps": env_steps,
                "ep_return": ret,
                "ep_len": length
            })
        if finished_eps:
            writers.episodes_f.flush()

        # log training metrics every log_every_steps
        if env_steps % args.log_every_steps == 0:
            writers.metrics_w.writerow({
                "env_steps": env_steps,
                "wall_s": f"{wall_s:.3f}",
                "actor_loss": f"{aL:.6f}",
                "critic_loss": f"{cL:.6f}",
                "entropy": f"{H:.6f}",
            })
            writers.metrics_f.flush()
            print(f"[{env_steps}] actorL={aL:.4f} criticL={cL:.4f} H={H:.3f}")

        # greedy eval every eval_every_steps
        if env_steps % args.eval_every_steps == 0:
            mean_r, min_r, max_r, traj_vals = greedy_eval(
                actor=actor,
                critic=critic,
                device=device,
                num_episodes=10,
                seed=args.seed,
            )
            writers.eval_w.writerow({
                "env_steps": env_steps,
                "wall_s": f"{wall_s:.3f}",
                "eval_return_mean": f"{mean_r:.1f}",
                "eval_return_min": f"{min_r:.1f}",
                "eval_return_max": f"{max_r:.1f}",
            })
            writers.eval_f.flush()

            np.save(os.path.join(run_dir, f"value_traj_step{env_steps}.npy"), traj_vals)
            print(f"[EVAL {env_steps}] mean={mean_r:.1f} min={min_r:.1f} max={max_r:.1f}")

    # cleanup
    try:
        venv.close()
    except Exception:
        pass
    writers.close()

    # IMPORTANT: plot_seed expects ONLY seed_dir
    plot_seed(run_dir)
    print(f"Done. Plots saved in: {os.path.join(run_dir, 'plots')}")


if __name__ == "__main__":
    main()
