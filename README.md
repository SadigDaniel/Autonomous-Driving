# Autonomous Driving — Imitation Learning and Certified Policies

A HighwayEnv research counterpart to the ACAS_XU project. The frozen 3M-step DQN teacher generates supervised action labels; a larger ReLU student learns to imitate it. The student is designed for subsequent SOCP verification, with a flat affine/ReLU architecture and linear action margins.

## Setup

Run commands from the repository root. The teacher zip is already tracked in Git. Python 3.11 and the teacher's versions of HighwayEnv, Gymnasium and SB3 are pinned. Install CPU or CUDA PyTorch as appropriate for your machine.

```bash
git clone https://github.com/SadigDaniel/Autonomous-Driving.git
cd Autonomous-Driving
conda create -n autonomous-driving python=3.11 pip -y
conda activate autonomous-driving
pip install -r requirements.txt
```

Alternatively, run `conda env create -f environment.yml`, then `conda activate autonomous-driving`. On a CPU-only Linux machine, you can install CPU PyTorch first with `pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu`, then run the requirements command. The cloned private repo requires your GitHub credentials.

## Train the student and evaluate

```bash
# Run the original DQN (headless).
python -m autonomous_driving.evaluate --agent teacher --episodes 100

# Collect observations, greedy expert actions, Q-values and episode seeds.
python -m autonomous_driving.generate_dataset --train-episodes 1000 --val-episodes 150 --test-episodes 100

# Train behavior cloning (automatic CPU/CUDA selection).
python -m autonomous_driving.train_student --epochs 40

# Evaluate both agents on identical held-out simulator seeds.
python -m autonomous_driving.evaluate --agent both --episodes 100

# Optional graphical demo (requires a graphical session).
python -m autonomous_driving.evaluate --agent student --episodes 1 --render
```

The teacher is loaded and run deterministically; it is never updated. The train, validation and test seed ranges are disjoint. The student uses cross-entropy against the teacher's chosen action; optionally pass `--kd-weight 0.2 --temperature 2` to distill its Q-value ranking too. Training prints train/val losses and teacher agreement each epoch, and saves the highest-validation-accuracy model (validation loss breaks ties), then reports held-out agreement. The closed-loop evaluation reports crash rate, average reward and mean speed per episode. The test observations originate from the teacher's trajectories; the student controls its own trajectories during closed-loop evaluation.

Larger datasets automatically move the validation and test seed ranges when necessary.
For example, 10,000 training episodes use seeds 1000–10999, 200 validation episodes
use 11000–11199, and 1,000 test episodes use 100000–100999. Check the allocation
without running the simulator by adding `--dry-run`:

```bash
python -m autonomous_driving.generate_dataset --train-episodes 10000 --val-episodes 200 --test-episodes 1000 --dry-run
```

Remove `--dry-run` to collect the dataset. The generator prints the matching evaluation
command and saves `seed_ranges.json` alongside the NPZ files. For very large datasets,
the test seed start can move beyond 100000; use the printed `--seed-start` when evaluating.

Dataset generation prints progress after the first episode, every 25 completed episodes,
and at least every 10 seconds while simulation steps continue. Each line includes
split and overall episode counts/percentages, decisions collected in the current split,
elapsed collection time, and approximate split/total ETAs. ETAs use the average time
per completed episode and initially show `estimating...`; they vary with episode lengths
and do not predict future NPZ compression time. Saving each split is reported separately.
Loading the teacher and initializing the simulator also print status messages.

```bash
python -m autonomous_driving.generate_dataset --train-episodes 10000 --val-episodes 200 --test-episodes 1000 --log-every 10 --log-seconds 5
```

No additional packages are needed. Progress is flushed as plain text for Windows consoles
and redirected log files. Pulling an update does not change an already running process;
the new logging applies on the next launch. Generation still saves each split only after
it finishes, so restarting discards that split's unsaved work.

## Record driving episodes as MP4

Use `--record` (also `--save-video`) to render and save each episode without opening a window:

```bash
python -m autonomous_driving.evaluate --agent teacher --episodes 1 --record
python -m autonomous_driving.evaluate --agent both --episodes 3 --record
```

Videos are saved under `results/videos/<agent>/`, for example
`results/videos/teacher/teacher-seedstart-100000-episode-0.mp4`.
Episode indices start at zero; the simulator seed equals the starting seed plus the index.
The recording includes intermediate physics frames at the simulation frequency (5 FPS
in the default configuration), so playback retains the simulated duration.
Add `--render` to record while also showing a live window on a graphical desktop.
Use `--video-dir path/to/videos` to choose another destination (this also enables recording).
Re-running with the same recording directory, agent and starting seed can overwrite those videos.
Recordings in the default results directory are excluded from Git.

MoviePy and its FFmpeg dependency are included in `requirements.txt`.
On an existing installation, run `pip install -r requirements.txt` after pulling these changes.
For headless recording, avoid `SDL_VIDEODRIVER=dummy` because HighwayEnv disables drawing in that mode.

## PGD student training and GPU execution

The student now supports optional PGD adversarial training. Only the four
neighbours' normalized `x`, `y`, `vx`, and `vy` can change: indices
`6..9`, `11..14`, `16..19`, and `21..24` (zero-based). Ego features,
presence flags, padded slots, and the observed-vehicle ordering stay fixed.
Empty neighbour rows reduce the number of active attack dimensions below 16.
The teacher, simulator configuration and original demonstration labels are unchanged.
This is an attack on perceived observations; it does not move the simulated cars.
Verification export uses exactly the same neighbour-only box.

By default, PGD uses normalized epsilon `[0.01, 0.01, 0.01, 0.01]`, step size
`[0.0025, 0.0025, 0.0025, 0.0025]`, a random start, 10 training iterations,
20 validation/test iterations, and one restart. On this three-lane road, those
epsilons correspond to 2 m longitudinally, 0.12 m laterally, and 0.8 m/s in
each velocity component (subject to clipping). These are configurable example
budgets, not measured sensor-error limits. The loss defaults to 50% clean
imitation loss plus 50% adversarial imitation loss. PGD maximizes cross-entropy
against the original clean teacher action. Optional Q distillation uses the
original teacher Q targets on both clean and perturbed observations.

Every epoch reports clean and PGD teacher agreement on training/validation,
with elapsed time. PGD checkpoint selection uses validation PGD agreement,
then PGD cross-entropy to break ties. The selected model is tested once on the
held-out split. Validation attacks use fixed random seeds and do not advance
the training RNG. Checkpoint metadata and `training_config.json` retain attack,
device, seed and environment settings; `training_metrics.json` is updated each
epoch. PGD agreement is an empirical attack result, not certified accuracy or
a collision-avoidance guarantee. Closed-loop evaluation below uses clean
observations; adversarial rollouts are a separate experiment.

The default PGD checkpoint is `checkpoints/student_pgd/best.pt`, so the clean
student checkpoint is preserved. A custom PGD `--output` must also be separate
from the clean/source checkpoint directory. PGD outputs are excluded from Git.

### RTX 2060 on Windows, NVIDIA driver 545.84

Driver 545.84 supports CUDA 12.1 PyTorch wheels. The CUDA version displayed by
`nvidia-smi` describes the driver capability, not the CUDA runtime of the
currently installed PyTorch package. Installing a separate CUDA Toolkit is not
required for these prebuilt PyTorch wheels.

The pinned teacher library (SB3 2.9.2) requires PyTorch >=2.8. The CUDA 12.1
wheel used here is PyTorch 2.5.1. Use a separate student GPU environment to
avoid changing the pinned teacher environment or resolving that conflict by
downgrading the teacher library. Training from the already-generated NPZ files
and student-only evaluation do not import SB3. Neither `requirements.txt` nor
any existing shell script needs modification. Keep generating teacher datasets
and running teacher comparisons in the original `autonomous-driving` environment.

In Anaconda Prompt / Windows CMD, stop any active CPU training with Ctrl+C,
then run from the repository root:

```bat
git pull --ff-only
conda create -n autonomous-driving-gpu python=3.11 pip -y
conda activate autonomous-driving-gpu
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install highway-env==1.12.1 gymnasium==1.4.0 numpy==2.4.6 "PyYAML>=6,<7"
python -c "import torch; print('PyTorch:', torch.__version__, 'CUDA build:', torch.version.cuda, 'available:', torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CUDA unavailable')"
```

The check should print `available: True` and the RTX 2060. Do not run
`pip install -r requirements.txt` inside this student-only environment: that
file intentionally retains the original teacher's package pins.

Train the PGD student on the existing dataset (a new run and optimizer):

```bat
python -m autonomous_driving.train_student --pgd --epochs 150 --batch-size 1024 --device cuda
```

To initialize from the clean student instead of random weights, append
`--init-from checkpoints/student/best.pt`. This is fine-tuning, not resuming
an interrupted optimizer state. Clean training on the GPU remains available
by omitting `--pgd`; it uses the original clean output directory.

Explicit attack controls, in `x y vx vy` order:

```bat
python -m autonomous_driving.train_student --pgd --epochs 150 --batch-size 1024 --device cuda --pgd-epsilon 0.01 0.01 0.01 0.01 --pgd-step-size 0.0025 0.0025 0.0025 0.0025 --pgd-steps 10 --pgd-eval-steps 20 --pgd-eval-restarts 5 --adv-weight 0.5
```

Use the same epsilon, evaluation iterations and restart count when comparing
models. More restarts make evaluation stronger and take longer. The script
selects CUDA automatically when available; `--device cuda` requires it and
reports an actionable error instead of falling back to CPU. Startup prints
the selected device, GPU name, PyTorch version and CUDA build. A running CPU
training process cannot be migrated by pulling code; restart it to use CUDA.
The HighwayEnv physics simulator continues to run on CPU.

Evaluate the resulting student's clean driving rollouts with GPU inference:

```bat
python -m autonomous_driving.evaluate --agent student --student checkpoints/student_pgd/best.pt --device cuda --episodes 100 --output results/student_pgd
```

If dataset generation printed a different held-out `--seed-start`, use that
value for matched evaluation. To monitor GPU use, run `nvidia-smi -l 1` in a
second terminal. For this small MLP, GPU utilization may be intermittent.

References: [PyTorch CUDA 12.1 installation](https://docs.pytorch.org/get-started/previous-versions/#v251),
[NVIDIA CUDA 12.1 driver compatibility](https://docs.nvidia.com/cuda/archive/12.1.0/cuda-toolkit-release-notes/),
and [SB3 2.9.2 dependencies](https://github.com/DLR-RM/stable-baselines3/blob/v2.9.2/setup.py).

## Network inputs and architecture

HighwayEnv supplies a 5×5 observation matrix: ego vehicle plus up to four neighbours, each with presence, x/y position and x/y velocity. These inputs are normalized by the simulator and flattened in row-major order. Do not renormalize them or change feature/order defaults for the teacher.

| Model | Architecture | Parameters |
|---|---|---:|
| Original ACAS_XU student | 10 → 64 → 64 → 5 | 5,189 |
| HighwayEnv DQN online Q-network | 25 → 256 → 256 → 5 | 73,733 |
| HighwayEnv imitation student | 25 → 256 → 256 → 256 → 5 | 139,525 |

The 3M refers to teacher training interactions. It is not the parameter count. The student has three ReLU hidden layers and five raw action scores. Outputs in order: 0 lane left, 1 maintain lane/speed target, 2 lane right, 3 increase target speed, 4 decrease target speed. The agent chooses the highest score. The model contains no softmax at inference.

## Verification-ready export

```bash
python -m autonomous_driving.export_verification --num-samples 100 --epsilon 0.01 0.01 0.01 0.01
```

This exports the student ONNX and a matching VNNLIB property per held-out observation, plus `socp_inputs.npz` with nominal observations, bound vectors and teacher labels. Epsilon values apply only to neighbours' normalized x, y, vx, vy, leaving the ego row, presence flags and padded rows fixed. Pass `--student checkpoints/student_pgd/best.pt` to export the PGD-trained model. See [verification/README.md](verification/README.md) for the margin objective, sign convention and limitations. Existing SOCP solver integration and formal closed-loop safety are future work.

## Layout

```text
autonomous_driving/       # simulation config, teacher, student, training and evaluation
configs/                  # pinned simulator settings and default architecture
checkpoints/teacher/      # original pretrained DQN checkpoint, source and license
checkpoints/student/      # best trained student (best.pt); local training logs
checkpoints/student_pgd/  # local PGD student and attack/training metadata (not versioned)
data/                     # generated demonstrations (not versioned)
results/                  # rollout evaluation summaries (not versioned)
verification/             # specification and export interface for SOCP
AGENTS.md                 # shared research instructions
CLAUDE.md                 # Claude reads AGENTS.md
requirements.txt          # installation requirements
environment.yml           # conda environment
```

Teacher source: [CS654-Final-Project](https://github.com/adamlizerbram/CS654-Final-Project) and [Hugging Face checkpoints](https://huggingface.co/adamlizerbram/cs654-final-project). The upstream DQN is used under Apache-2.0; provenance and checksum are in the teacher checkpoint directory. This is a simulation research project; imitation agreement is not a proof of collision avoidance.
