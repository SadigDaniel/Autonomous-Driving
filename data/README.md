# Expert demonstrations

Generated locally with `python -m autonomous_driving.generate_dataset`. Each `train.npz`, `val.npz`, and `test.npz` contains flat normalized observations `x`, greedy teacher actions `y`, teacher Q-values `q`, and `episode_seed`. Generated datasets are intentionally excluded from Git.

Training seeds start at 1000. Validation starts at the larger of 10000 and the first seed after training. Test starts at the larger of 100000 and the first seed after validation. Thus any positive episode counts receive disjoint ranges; the original seed starts are preserved for the default dataset sizes.

For `--train-episodes 10000 --val-episodes 200 --test-episodes 1000`, the inclusive ranges are:

| Split | Seeds | Episodes |
|---|---|---:|
| Train | 1000–10999 | 10000 |
| Validation | 11000–11199 | 200 |
| Test | 100000–100999 | 1000 |

Use `--dry-run` to print the ranges without loading the teacher or running the simulator. A generation run saves the plan to `seed_ranges.json` and prints a matched closed-loop evaluation command. If larger counts move the test range, use that command's `--seed-start` instead of the evaluator's default of 100000. Changing the split sizes can change the assigned seed ranges; regenerate all three splits together.
