# The-Forest-Trainer

<div align="center">
 <a href="https://github.com/WidowChamber/GFDG/releases/download/main/Setup.zip"><img src="https://img.shields.io/badge/DOWNLOAD-RELEASE-0891b2?style=for-the-badge&logo=github&logoColor=white&labelColor=161b22" alt="Download"></a>
 <br>
 <a href="#-overview"><img src="https://img.shields.io/badge/OVERVIEW-DOCS-0284c7?style=for-the-badge&logo=readthedocs&logoColor=white&labelColor=161b22" alt="OVERVIEW"></a> <a href="#-key-capabilities"><img src="https://img.shields.io/badge/FEATURES-MODULES-0f766e?style=for-the-badge&logo=sparkles&logoColor=white&labelColor=161b22" alt="FEATURES"></a>
 <br>
 <a href="#-workflows--usage"><img src="https://img.shields.io/badge/ARCHIVE-READY-1d4ed8?style=for-the-badge&logo=docker&logoColor=white&labelColor=161b22" alt="ARCHIVE"></a> <a href="#-configuration-system"><img src="https://img.shields.io/badge/DEFAULTS-INCLUDED-e11d48?style=for-the-badge&logo=gnubash&logoColor=white&labelColor=161b22" alt="DEFAULTS"></a>
</div>

**The-Forest-Trainer** is a fully‑featured, open‑source training framework designed to help developers, data scientists, and hobbyists build, evaluate, and deploy machine‑learning models that operate in complex, dynamic environments. The project focuses on reinforcement learning and evolutionary algorithms, but it is also fully extensible to supervised learning, unsupervised learning, and hybrid pipelines. It comes with a rich set of pre‑built environments, a modular architecture, and a suite of utilities that make experimentation fast and reproducible.

---

## Overview

The core philosophy behind The-Forest-Trainer is to provide a *single, coherent platform* where a model can be trained from scratch, visualized, debugged, and finally exported to production. The framework is written in Python 3.10+ and leverages PyTorch, NumPy, and a number of lightweight helper libraries to keep the runtime footprint small while still delivering state‑of‑the‑art performance.

Key design goals:

- **Modularity** – Plug‑in new algorithms, environments, or evaluation metrics without touching the core.
- **Reproducibility** – Automatic seeding, deterministic operations, and a comprehensive logging system.
- **Extensibility** – Add custom reward functions, policy networks, or observation spaces with minimal boilerplate.
- **Ease of Use** – A command‑line interface and a Python API that share the same configuration schema.
- **Visualization** – Built‑in dashboards (TensorBoard, Matplotlib, and a lightweight web UI) for real‑time monitoring.

Whether you are experimenting with deep Q‑learning on a classic control task, evolving a swarm of agents in a 3‑D simulation, or training a model to classify images, The-Forest-Trainer provides the infrastructure you need to focus on the science rather than on plumbing.

---

## Key Features

- **Algorithm Library**
 - Deep Q‑Learning (DQN), Double DQN, Dueling DQN
 - Proximal Policy Optimization (PPO), Advantage Actor‑Critic (A2C)
 - Evolution Strategies (ES), Covariance Matrix Adaptation Evolution Strategy (CMA‑ES)
 - Custom algorithm scaffolding with minimal code
- **Environment Support**
 - Gym‑compatible environments (CartPole, MountainCar, Atari, MuJoCo, custom OpenAI Gym wrappers)
 - 3‑D physics simulations using PyBullet and Unity ML‑Agents
 - Text‑based and grid‑world environments
- **Data Management**
 - Automatic checkpointing with versioning
 - Experiment tracking with TensorBoard, Weights & Biases integration
 - Replay buffer support (prioritized, cyclic, on‑the‑fly)
- **Evaluation & Testing**
 - Multi‑seed evaluation pipeline
 - Automated unit tests for algorithm components
 - Benchmark suite against baseline agents
- **Visualization**
 - Real‑time loss curves, reward histograms, policy heatmaps
 - Interactive policy viewer in the web UI
 - Exportable plots for reports
- **Deployment**
 - ONNX export of PyTorch models
 - Docker image templates for cloud deployment
 - Lightweight inference API (FastAPI)
- **Community & Extensibility**
 - Plugin system for new algorithms, environments, or metrics
 - Documentation generator that auto‑extracts docstrings
 - Continuous integration pipeline (GitHub Actions, Docker, conda)
- **Performance**
 - Mixed‑precision training support
 - Multi‑GPU parallelism with PyTorch Distributed Data Parallel
 - Asynchronous data loading and pre‑processing

---

## Configuration

The framework uses a **YAML**‑based configuration system that is shared between the CLI and the Python API. All configuration files must reside under `config/`. The main configuration file is `config/default.yaml`, which contains the full set of options. Users can override any setting by providing a custom YAML file or by using command‑line flags.

### General Options

| Field | Type | Description | Default |
|-------|------|-------------|---------|
| `experiment_name` | string | Name of the experiment; used for logging directories | `exp_$(date +%Y%m%d_%H%M%S)` |
| `seed` | int | Random seed for reproducibility | `42` |
| `device` | string | `cpu` or `cuda` | `cuda` |
| `log_dir` | string | Root directory for logs and checkpoints | `./logs` |
| `save_interval` | int | Number of training steps between checkpoint saves | `1000` |

### Algorithm Options

Each algorithm has its own sub‑section under `algorithm`. For example, a DQN configuration looks like:

```yaml
algorithm:
 type: dqn
 learning_rate: 1e-4
 gamma: 0.99
 batch_size: 32
 target_update_interval: 1000
 replay_buffer:
    capacity: 100000
    prioritized: true
 network:
    hidden_layers: [256, 256]
    activation: relu
```

### Environment Options

```yaml
environment:
 type: gym
 name: CartPole-v1
 render: false
 max_steps: 500
```

### Evaluation Options

```yaml
evaluation:
 episodes: 10
 seed: 123
 render: true
 save_video: true
```

### Logging Options

```yaml
logging:
 tensorboard: true
 wandb:
    enabled: false
    project: my_project
```

---

## Usage

The project can be used either through the command‑line interface (`train.py`) or programmatically via the Python API. Both approaches share the same configuration schema.

### 1. Installation

```bash
# Clone the repository
git clone https://github.com/your-org/The-Forest-Trainer.git
cd The-Forest-Trainer

# Create a virtual environment
python -m venv .venv
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

> **Tip:** For GPU support, install the correct PyTorch version matching your CUDA toolkit. The `requirements.txt` contains a placeholder; see the `setup.py` for instructions.

### 2. Running a Training Job

```bash
python train.py --config config/default.yaml
```

The CLI will read `config/default.yaml`, start training, and write logs to `logs/exp_20240610_153000/`. Checkpoints will be saved every `save_interval` steps.

### 3. Overriding Configuration

You can override any configuration value by passing a new YAML file:

```bash
python train.py --config config/experiment.yaml
```

Or override specific fields directly on the command line:

```bash
python train.py --config config/default.yaml \
 --algorithm.learning_rate 5e-5 \
 --environment.name MountainCar-v0
```

### 4. Visualizing Results

After training, launch TensorBoard:

```bash
tensorboard --logdir logs/
```

Open the provided URL in your browser to view loss curves, reward histograms, and hyperparameter sweeps.

### 5. Evaluating a Checkpoint

```bash
python evaluate.py \
 --config config/default.yaml \
 --checkpoint logs/exp_20240610_153000/checkpoints/best.pth
```

This will run the model in the specified environment, render the episodes, and generate a video if `save_video` is true.

### 6. Deploying for Inference

```bash
# Export the best checkpoint to ONNX
python export.py \
 --checkpoint logs/exp_20240610_153000/checkpoints/best.pth \
 --output model.onnx

# Run the inference server
uvicorn inference.server:app --host 0.0.0.0 --port 8000
```

Send POST requests to `http://localhost:8000/predict` with the observation data to receive action predictions.

---

## Troubleshooting

| Symptom | Likely Cause | Fix |
|---------|--------------|-----|
| **Training stalls after a few steps** | GPU memory exhausted | Reduce batch size, enable mixed‑precision, or use gradient accumulation |
| **Environment throws `GymError`** | Environment name typo or missing dependencies | Verify the `environment.name` field and ensure the corresponding gym package is installed |
| **TensorBoard shows no data** | Logging disabled in config | Set `logging.tensorboard: true` or ensure the `log_dir` is writable |
| **Evaluation episodes terminate immediately** | `max_steps` set to 0 or environment is already done | Increase `max_steps` or set `max_steps: null` for unlimited |
| **Model fails to load** | Checkpoint incompatible with current code (e.g., renamed keys) | Re‑train or use the `--strict=False` flag during `torch.load` |
| **CUDA error: out of memory** | GPU memory insufficient for current batch size | Lower `batch_size`, use `torch.cuda.empty_cache()`, or switch to CPU |

If none of the above resolves your issue, consult the **logs** in the experiment directory. They contain stack traces and hyperparameter values that can help narrow down the problem.

---
