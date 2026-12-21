# Starter imitation student

The tracked `best.pt` is a trained PyTorch checkpoint, not random initialization. It is an initial behavior-cloning baseline for experimentation, not a production or certified-safe driving policy.

- Architecture: 25 → 256 → 256 → 256 → 5 (ReLU), 139,525 parameters.
- Frozen expert: the included DQN trained for 3M interactions, seed 0.
- Training: clean cross-entropy on greedy teacher labels; AdamW, learning rate 0.001, weight decay 0.0001, batch size 256, seed 0, CPU, 200 epochs. The best validation checkpoint was epoch 189.
- Demonstrations: 240 train episodes (6,629 decisions), 40 validation episodes (1,164 decisions), and 30 held-out test episodes (783 decisions). Splits are episode-separated.
- Best validation teacher agreement: 78.87%; held-out teacher agreement: 72.41%. These are action-agreement metrics on teacher rollouts, not closed-loop safety metrics.
- SHA-256 of `best.pt`: `e6d2dba11f11aaca09f1131a0aa6d3d3194367b07ea8b5bc34bd39a0e15fcc19`.
- Export smoke test: ONNX agreed with PyTorch on 10 held-out inputs; corresponding VNNLIB properties generated. No SOCP certificates have been computed yet.

Run from the repo root:

```bash
python -m autonomous_driving.evaluate --agent student --episodes 1 --render
```

For the same training protocol, generate the dataset and train into a separate directory so the provided checkpoint is preserved:

```bash
python -m autonomous_driving.generate_dataset --train-episodes 240 --val-episodes 40 --test-episodes 30
python -m autonomous_driving.train_student --epochs 200 --threads 4 --device cpu --output checkpoints/student/retrained
```

The default dataset generation script uses 1,000 train episodes, 150 validation episodes and 100 test episodes for a larger subsequent run. Results may differ slightly across platforms; the published baseline is preliminary. See `training_metrics.json` for the complete training history.

## Closed-loop smoke test

Matched 10 episodes (seeds 100000–100009): teacher crash rate 10%, student 60%; mean cumulative rewards 27.14 and 16.69 respectively. These small-sample checks demonstrate that both policies execute successfully, not that the student reproduces the teacher's safety or reward performance. A larger dataset and further imitation evaluation are required before treating the student as a strong research baseline. The exact summary is in `evaluation.json`.
