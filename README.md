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

## Network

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

This exports the student ONNX and a matching VNNLIB property per held-out observation, plus `socp_inputs.npz` with nominal observations, bound vectors and teacher labels. Epsilon values apply to normalized x, y, vx, vy, leaving presence and padded rows fixed. See [verification/README.md](verification/README.md) for the margin objective, sign convention and limitations. Existing SOCP solver integration and formal closed-loop safety are future work.

## Layout

```text
autonomous_driving/       # simulation config, teacher, student, training and evaluation
configs/                  # pinned simulator settings and default architecture
checkpoints/teacher/      # original pretrained DQN checkpoint, source and license
checkpoints/student/      # best trained student (best.pt); local training logs
data/                     # generated demonstrations (not versioned)
results/                  # rollout evaluation summaries (not versioned)
verification/             # specification and export interface for SOCP
AGENTS.md                 # shared research instructions
CLAUDE.md                 # Claude reads AGENTS.md
requirements.txt          # installation requirements
environment.yml           # conda environment
```

Teacher source: [CS654-Final-Project](https://github.com/adamlizerbram/CS654-Final-Project) and [Hugging Face checkpoints](https://huggingface.co/adamlizerbram/cs654-final-project). The upstream DQN is used under Apache-2.0; provenance and checksum are in the teacher checkpoint directory. This is a simulation research project; imitation agreement is not a proof of collision avoidance.
