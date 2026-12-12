# After-the-fact learning-rate and dropout check (exploratory)

Run 2026-11-30, after the frozen test, by `tools/hparam_check.py`. Model B (one-frame CNN), the same Gold run and recipe as the reported models; one setting changed at a time, seeds 0, 1 and 2. Metric: validation MAE at the kept epoch on B's own validation laps (steering units, −1 to +1; lower is better), the number that picks the epoch and the seed. No test-track data. No model was changed or re-selected, and nothing here was driven.

**What this is and isn't.** A one-factor-at-a-time sensitivity check around the settings I had fixed before training, not a hyperparameter optimisation: learning rate and dropout were never varied together, nothing else was varied, and only B was retrained. Lower validation error here says nothing about driving; in this project the lowest validation error (R) drove worst on the unseen tracks.

| Setting | Changed | Val MAE mean | SD (3 seeds) | Seed 0 | Seed 1 | Seed 2 | Kept epochs | Epochs run | Minutes |
|---|---|---|---|---|---|---|---|---|---|
| lr 0.0001, dropout 30% | learning rate | 0.0765 | 0.0005 | 0.0767 | 0.0759 | 0.0768 | 16/27/24 | 22/33/30 | 2.3/3.5/3.2 |
| lr 0.0003, dropout 30% | learning rate | 0.0765 | 0.0002 | 0.0766 | 0.0762 | 0.0766 | 9/19/14 | 15/25/20 | 1.6/2.6/2.0 |
| lr 0.001, dropout 30% | as used (both) | 0.0764 | 0.0005 | 0.0768 | 0.0759 | 0.0763 | 8/8/9 | 14/14/15 | 1.5/1.5/1.5 |
| lr 0.003, dropout 30% | learning rate | 0.0755 | 0.0006 | 0.0757 | 0.0758 | 0.0748 | 16/7/14 | 22/13/20 | 2.2/1.4/2.1 |
| lr 0.01, dropout 30% | learning rate | 0.2469 | 0.0026 | 0.2439 | 0.2483 | 0.2486 | 3/2/4 | 9/8/10 | 1.0/0.9/1.1 |
| lr 0.001, dropout 0% | dropout | 0.0790 | 0.0007 | 0.0787 | 0.0785 | 0.0798 | 3/6/5 | 9/12/11 | 1.0/1.3/1.1 |
| lr 0.001, dropout 10% | dropout | 0.0772 | 0.0002 | 0.0775 | 0.0771 | 0.0772 | 3/5/5 | 9/11/11 | 1.0/1.1/1.2 |
| lr 0.001, dropout 50% | dropout | 0.0752 | 0.0007 | 0.0753 | 0.0746 | 0.0759 | 9/11/12 | 15/17/18 | 1.6/1.7/1.9 |

Minutes are training time per seed (seed 0/1/2), including the per-epoch validation pass.

**Consistency:** all 24 runs match on everything except learning rate, dropout and seed: Gold run 20261114T020630Z, frames 120,176 train / 26,603 validation, 386,619 weights, input [80, 160], early stop after 6 epochs without gain (cap 40; 0 runs reached the cap), identical code hashes.

**Rerun vs the original B** (2026-11-14, older code: recipe matches, frames match, code differs):

- seed 0: original 0.0768, rerun 0.0768
- seed 1: original 0.0759, rerun 0.0759
- seed 2: original 0.0763, rerun 0.0763
