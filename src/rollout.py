from dataclasses import dataclass
import numpy as np
import gymnasium as gym
import torch


@dataclass
class RolloutBatch:
    obs: torch.Tensor            # [T,K,obs_dim]
    actions: torch.Tensor        # [T,K]
    rewards_learn: torch.Tensor  # [T,K]
    rewards_log: torch.Tensor    # [T,K]
    next_obs: torch.Tensor       # [T,K,obs_dim]
    terminated: torch.Tensor     # [T,K]
    truncated: torch.Tensor      # [T,K]


class VectorRunner:
    """
    K parallel envs using SyncVectorEnv.
    Gymnasium 1.2.3 SyncVectorEnv has NO reset_done(), so we reset done envs manually via env.envs[i].reset().
    Also tracks episodic return/length for logging training episodic returns.
    """
    def __init__(self, K: int, seed: int):
        self.K = K
        env_fns = [lambda: gym.make("CartPole-v1") for _ in range(K)]
        self.env = gym.vector.SyncVectorEnv(env_fns)

        self.base_seed = seed
        obs, _ = self.env.reset(seed=[self.base_seed + i for i in range(K)])
        self.obs = obs

        self.ep_return = np.zeros((K,), dtype=np.float32)
        self.ep_len = np.zeros((K,), dtype=np.int32)

    def close(self):
        self.env.close()

    def _reset_one(self, i: int):
        # Reset only env i (works for SyncVectorEnv because it exposes envs list)
        obs_i, _ = self.env.envs[i].reset()
        return obs_i

    def collect(self, actor, n: int, reward_mask_p: float, device: torch.device):
        T = n
        K = self.K
        obs_dim = self.obs.shape[-1]

        obs_buf = np.zeros((T, K, obs_dim), dtype=np.float32)
        act_buf = np.zeros((T, K), dtype=np.int64)
        rlog_buf = np.zeros((T, K), dtype=np.float32)
        rlearn_buf = np.zeros((T, K), dtype=np.float32)
        nobs_buf = np.zeros((T, K, obs_dim), dtype=np.float32)
        term_buf = np.zeros((T, K), dtype=np.float32)
        trunc_buf = np.zeros((T, K), dtype=np.float32)

        finished_eps = []  # list of (return, length)

        for t in range(T):
            obs_buf[t] = self.obs

            obs_t = torch.tensor(self.obs, dtype=torch.float32, device=device)
            with torch.no_grad():
                logits = actor(obs_t)
                probs = torch.softmax(logits, dim=-1)
                actions = torch.multinomial(probs, num_samples=1).squeeze(-1)

            act = actions.cpu().numpy()
            act_buf[t] = act

            next_obs, rewards, terminated, truncated, _ = self.env.step(act)

            rewards = rewards.astype(np.float32)
            rlog_buf[t] = rewards

            # learner reward masking (Agent 1)
            if reward_mask_p > 0.0:
                mask = (np.random.rand(K) > reward_mask_p).astype(np.float32)
                rlearn_buf[t] = rewards * mask
            else:
                rlearn_buf[t] = rewards

            nobs_buf[t] = next_obs
            term_buf[t] = terminated.astype(np.float32)
            trunc_buf[t] = truncated.astype(np.float32)

            # update episodic trackers using TRUE rewards (not masked)
            self.ep_return += rewards
            self.ep_len += 1

            done = np.logical_or(terminated, truncated)
            if np.any(done):
                done_idxs = np.where(done)[0]
                for i in done_idxs:
                    finished_eps.append((float(self.ep_return[i]), int(self.ep_len[i])))
                    self.ep_return[i] = 0.0
                    self.ep_len[i] = 0

                    # reset just this env and overwrite next_obs[i]
                    next_obs[i] = self._reset_one(i)

            self.obs = next_obs

        batch = RolloutBatch(
            obs=torch.tensor(obs_buf, dtype=torch.float32, device=device),
            actions=torch.tensor(act_buf, dtype=torch.int64, device=device),
            rewards_learn=torch.tensor(rlearn_buf, dtype=torch.float32, device=device),
            rewards_log=torch.tensor(rlog_buf, dtype=torch.float32, device=device),
            next_obs=torch.tensor(nobs_buf, dtype=torch.float32, device=device),
            terminated=torch.tensor(term_buf, dtype=torch.float32, device=device),
            truncated=torch.tensor(trunc_buf, dtype=torch.float32, device=device),
        )
        return batch, finished_eps
