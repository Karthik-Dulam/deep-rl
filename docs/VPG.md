# VPG (Vanilla Policy Gradient) — Work Plan + References

This repo currently has an early “policy gradient” prototype in [`main.py`](../main.py) (see `policy_gradient_algo()`).

Goal: turn it into a **clean VPG baseline** (Spinning Up style) with a **rollout buffer**, **returns-to-go**, **boundary handling**, and a **value-function baseline** (optionally with **GAE(λ)** advantages).

---

## References (get-to-work links)

### Practical implementation reference (recommended)
- Spinning Up (OpenAI) — **Vanilla Policy Gradient (VPG)**
  - https://spinningup.openai.com/en/latest/algorithms/vpg.html
- Spinning Up — **PPO** (for later; same buffer + advantage normalization patterns)
  - https://spinningup.openai.com/en/latest/algorithms/ppo.html
- Spinning Up — **Key concept: Advantage Estimation**
  - https://spinningup.openai.com/en/latest/spinningup/rl_intro3.html
- Spinning Up — **Implementation reference: `discount_cumsum` + `GAE-Lambda` / `finish_path` (trajectory buffer code)**
  - https://spinningup.openai.com/en/latest/_modules/spinup/algos/pytorch/vpg/vpg.html

### Papers (primary)
- **GAE:** Schulman et al. (2015) — *High-Dimensional Continuous Control Using Generalized Advantage Estimation*
  - Arxiv: https://arxiv.org/abs/1506.02438
- **Policy gradients (classic):** Sutton et al. (2000) — *Policy Gradient Methods for Reinforcement Learning with Function Approximation*
  - PDF search page: https://papers.nips.cc/paper_files/paper/1999/hash/464d828b85b0bed98e80ade0a5c43b0f-Abstract.html

### Local PDFs you already downloaded
(Absolute paths on this machine; adjust if you moved them.)
- PPO (2017): `/Users/dulamk/.openclaw/workspace/rl-papers/ppo-clip-2017.pdf`
- TRPO (2015): `/Users/dulamk/.openclaw/workspace/rl-papers/trpo-2015.pdf`
- GAE (2015): `/Users/dulamk/.openclaw/workspace/rl-papers/gae-2015.pdf`
- Sutton policy gradients (2000): `/Users/dulamk/.openclaw/workspace/rl-papers/sutton-2000-policy-gradient.pdf`

If filenames differ, search in that folder.

---

## TODO (finish VPG cleanly)

### 1) Rollout Buffer (core infrastructure)
Create a buffer that stores per-timestep data across an epoch:
- `obs_t`, `act_t`, `rew_t`, `done_t`
- `logp_t` (policy log-prob; PPO needs this later too)
- `val_t` (baseline value prediction)

Required methods (Spinning Up pattern):
- `store(obs, act, rew, val, logp, done)`
- `finish_path(last_val)`
- `get()` → returns tensors: `obs, act, adv, ret, logp`

### 2) Returns-to-go (discounted)
Compute rewards-to-go from raw rewards (not centered rewards):
- Discount factor `gamma` (e.g. 0.99)
- For each trajectory:
  - `ret_t = r_t + gamma * ret_{t+1}` (backwards recursion)

### 3) Boundary handling (terminal vs truncated)
You need correct handling when a trajectory ends:
- If **terminal** (environment done): `last_val = 0`
- If **truncated/time-limit/epoch cut**: `last_val = V(s_last)`

This is exactly what `finish_path(last_val)` is for.

### 4) Baseline + Advantage estimation (start simple, then GAE)
Start with the simplest baseline advantage:
- `adv_t = ret_t - val_t`

Then upgrade to **GAE(λ)** (recommended):
- Deltas: `delta_t = r_t + gamma * v_{t+1} - v_t`
- Advantages: `adv_t = discount_cumsum(delta, gamma*lam)`

Also do:
- Advantage normalization: `adv = (adv - adv.mean()) / (adv.std() + 1e-8)`

### 5) Losses and update step
- Policy loss:
  - `pi_loss = -(logp * adv).mean()`
- Value loss:
  - `v_loss = ((V(obs) - ret)**2).mean()`
- Optimizers:
  - either separate `pi_optimizer` + `vf_optimizer` or careful combined step

---

## Minimal equation cheat-sheet
- Returns-to-go:
  - \(R_t = \sum_{k=0}^{T-t-1} \gamma^k r_{t+k}\)
- VPG gradient estimator:
  - \(\nabla_\theta J \approx \mathbb{E}[\nabla_\theta \log \pi_\theta(a_t|s_t)\, A_t]\)
- GAE:
  - \(\delta_t = r_t + \gamma V(s_{t+1}) - V(s_t)\)
  - \(A_t = \sum_{l\ge 0} (\gamma\lambda)^l \delta_{t+l}\)

---

## Notes about current code
Current prototype does *not* compute proper discounted returns and does not have a value baseline. It currently uses reward-centering and a cumsum trick that isn’t VPG.

Next step: implement `RolloutBuffer` + `finish_path` and refactor `policy_gradient_algo()` to use it.
