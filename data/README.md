# Expert demonstrations

Generated locally with `python -m autonomous_driving.generate_dataset`. Each `train.npz`, `val.npz`, and `test.npz` contains flat normalized observations `x`, greedy teacher actions `y`, teacher Q-values `q`, and `episode_seed`. Seeds start at 1000, 10000 and 100000 respectively and remain disjoint. Generated datasets are intentionally excluded from Git.
