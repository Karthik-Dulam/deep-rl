# RL Task List (rolling)

Rules:

- Single rolling file (no new file per day).
- Add tasks under a date tag.
- Use checkboxes.
- When finished, mark **[x]** only for tasks finished the day the task was assigned
- Prepend everyday

---

## 🏷️ 2026-02-05

- [ ] Baseline commit so diffs work (git add -A; git commit -m "baseline")
- [ ] Replace current RolloutBuffer with real trajectory buffer (store/finish_path/get)
- [ ] Implement returns-to-go (discounted, backward) + advantage = ret - val
- [ ] Boundary handling: terminal vs truncation (finish_path(last_val))
- [ ] Implement value loss + total loss + update step (remove placeholders)
- [ ] Run short sanity run (200–1000 steps) and check return/value/entropy trends
