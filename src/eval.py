import numpy as np
import gymnasium as gym
import torch


def evaluate_greedy(actor, critic, episodes: int = 10, seed: int = 123, num_envs: int = 5):
    """
    Greedy evaluation (argmax policy) with multiple envs via SyncVectorEnv.
    Gymnasium 1.2.3 SyncVectorEnv has NO reset_done(), so we reset done envs manually.
    Returns: mean_return, returns_list, traj_values (V(s_t) on one full episode)
    """
    device = next(actor.parameters()).device

    num_envs = max(1, min(num_envs, episodes))
    env_fns = [lambda: gym.make("CartPole-v1") for _ in range(num_envs)]
    venv = gym.vector.SyncVectorEnv(env_fns)

    obs, _ = venv.reset(seed=[seed + i for i in range(num_envs)])

    finished_returns = []
    ongoing_returns = np.zeros((num_envs,), dtype=np.float32)

    traj_values = None
    record_env = 0
    recording = True
    values_buf = []

    while len(finished_returns) < episodes:
        obs_t = torch.tensor(obs, dtype=torch.float32, device=device)
        with torch.no_grad():
            logits = actor(obs_t)
            actions = torch.argmax(logits, dim=-1)
            vals = critic(obs_t).squeeze(-1)

        if recording:
            values_buf.append(float(vals[record_env].item()))

        obs, rewards, terminated, truncated, _ = venv.step(actions.cpu().numpy())
        ongoing_returns += rewards.astype(np.float32)

        done = np.logical_or(terminated, truncated)
        if np.any(done):
            done_idxs = np.where(done)[0]
            for i in done_idxs:
                finished_returns.append(float(ongoing_returns[i]))
                if recording and i == record_env:
                    traj_values = np.array(values_buf, dtype=np.float32)
                    recording = False

                # reset only env i
                obs_i, _ = venv.envs[i].reset()
                obs[i] = obs_i
                ongoing_returns[i] = 0.0

        if len(finished_returns) >= episodes:
            break

    venv.close()
    return float(np.mean(finished_returns[:episodes])), finished_returns[:episodes], traj_values
