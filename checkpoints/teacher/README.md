# Frozen teacher

- Upstream: https://github.com/adamlizerbram/CS654-Final-Project
- Checkpoint: `models/dqn_3m/dqn_seed0.zip`; also available from https://huggingface.co/adamlizerbram/cs654-final-project
- Training: DQN, 3,000,000 simulator interactions, seed 0; Stable-Baselines3 2.9.2, two 256-unit hidden layers.
- Source Git blob: `925ca532a8b433ccd11f0588c95ed8b6827023bd`
- SHA-256: `190e993bdae69c288b6ca5a005607562fb1cc0fb8c86b3d3a62295686d82818e`
- License: upstream Apache-2.0 (copy in LICENSE). This file is unmodified; the environment config is based on the upstream config with explicit observation defaults for reproducibility.

The checkpoint is included in this repository and is frozen during student training. Its policy is an imitation expert, not a formal safety oracle.
