import torch
from torch.distributions import Categorical


def compute_targets_advantages(batch, critic, gamma: float, values: torch.Tensor):
    """
    n-step returns over rollout length T.

    values: V(s_t) computed WITH grad, shape [T,K]
    next_vals: V(s_{t+1}) computed WITHOUT grad, shape [T,K]

    Correct handling:
      - terminated: NO bootstrap
      - truncated: bootstrap allowed (time-limit), but do not leak into next episode
    """
    T, K = batch.rewards_learn.shape

    with torch.no_grad():
        next_vals = critic(batch.next_obs.reshape(-1, batch.next_obs.shape[-1]))
        next_vals = next_vals.view(T, K)

    terminated = batch.terminated.bool()
    truncated = batch.truncated.bool()

    ended = terminated | truncated
    bootstrap_ok = (~terminated).float()  # truncation OK, termination not

    targets = torch.zeros((T, K), device=batch.rewards_learn.device, dtype=torch.float32)

    # running holds G_{t+1} while sweeping backward
    running = next_vals[-1].clone()  # rollout boundary bootstrap (used if last step not ended)

    for t in reversed(range(T)):
        not_ended = (~ended[t]).float()
        ended_t = ended[t].float()

        # If ended at t: r_t + gamma * bootstrap_ok * V(next_obs_t)
        # Else:         r_t + gamma * running
        running = (
            batch.rewards_learn[t]
            + gamma * (not_ended * running + ended_t * bootstrap_ok[t] * next_vals[t])
        )
        targets[t] = running

    advantages = targets - values
    return targets, advantages


def actor_critic_losses(batch, actor, critic, gamma: float, entropy_beta: float = 0.01):
    """
    Recompute policy logits and values WITH gradients from stored obs/actions.
    This fixes your backward() error and is the correct A2C implementation pattern.
    """
    T, K, obs_dim = batch.obs.shape

    obs_flat = batch.obs.reshape(-1, obs_dim)        # [T*K, obs_dim]
    actions_flat = batch.actions.reshape(-1)         # [T*K]

    # WITH grad:
    logits = actor(obs_flat)                          # [T*K, act_dim]
    dist = Categorical(logits=logits)
    logprobs = dist.log_prob(actions_flat).view(T, K)  # [T,K]
    entropy = dist.entropy().mean()

    values = critic(obs_flat).view(T, K)              # [T,K] WITH grad

    targets, advantages = compute_targets_advantages(batch, critic, gamma, values)

    # critic loss
    critic_loss = torch.mean((values - targets) ** 2)

    # actor loss
    actor_loss = -(logprobs * advantages.detach()).mean() - entropy_beta * entropy

    return actor_loss, critic_loss, entropy
