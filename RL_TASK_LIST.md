# RL Task List (rolling)

Rules:

- Single rolling file (no new file per day).
- Add tasks under a date tag.
- Use checkboxes.
- When finished, mark **[x]** only for tasks finished the day the task was assigned
- Prepend everyday

---

## 🏷️ 2026-02-11

- [x] Run smoke checks for actor-critic training loop
- [ ] Run smoke checks for policy-gradient training loop
- [x] Run sanity training for actor-critic and check return/value/entropy behavior
- [ ] Run short sanity training for policy-gradient and check return/entropy behavior

## 🏷️ 2026-02-09

- [x] Convert vector env boundaries to Torch tensors (`obs`, `actions`, `rewards`, `done` masks)
- [x] Fix GAE/value tensor shapes (`values` should include bootstrap value at `t+1`)
- [x] Implement critic target as `returns = advantages + values[:-1]` and MSE value loss
- [x] Decide and apply terminal/truncation bootstrap policy consistently in delta/GAE
- [x] Add a smoke test for `gym.make("LineWorld")` and `gym.make_vec(...)` step/reset loop
- [ ] Run a short sanity training run (200-1000 steps) and log/check return/value/entropy trends

## 🏷️ 2026-02-08

- [x] Convert `LineWorld` to a Gymnasium-compatible env class (`reset`/`step` API)
- [x] Add `observation_space` and `action_space` definitions for `LineWorld`
- [x] Return Gymnasium step tuple: `(obs, reward, terminated, truncated, info)`
- [ ] Update training loop to consume Gymnasium outputs (`terminated`/`truncated`)
- [ ] Add a short smoke test to verify Gymnasium env interaction works end-to-end

## 🏷️ 2026-02-07

- [x] Keep/use existing RolloutBuffer as trajectory storage for per-step data
- [x] Implement backward discounted returns-to-go + advantage = ret - val
- [ ] Boundary handling: terminal vs truncation (finish_path(last_val))
- [x] Implement value loss + total loss + update step (remove placeholders)
- [ ] Run short sanity run (200–1000 steps) and check return/value/entropy trends

## 🏷️ 2026-02-05

- [x] Baseline commit so diffs work (git add -A; git commit -m "baseline")
- [ ] Keep/use existing RolloutBuffer as trajectory storage for per-step data
- [ ] Implement backward returns-to-go + advantage = ret - val (currently undiscounted)
- [ ] Boundary handling: terminal vs truncation (finish_path(last_val))
- [ ] Implement value loss + total loss + update step (remove placeholders)
- [ ] Run short sanity run (200–1000 steps) and check return/value/entropy trends
