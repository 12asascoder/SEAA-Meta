# 🧠 Self-Evolving AI Alignment Arena (SEAA)

> **A Multi-Agent Reinforcement Learning Environment for Studying Alignment Failures and Emergent Deception**

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](https://opensource.org/licenses/MIT)
[![Docker](https://img.shields.io/badge/Docker-Ready-blue.svg)](https://www.docker.com/)

---

## 🎯 Overview

SEAA is a research-grade multi-agent reinforcement learning environment that simulates emergent deception, reward hacking, and alignment failures in AI systems. Agents learn to cooperate, defect, and deceive each other in a controlled setting — providing measurable, observable data on alignment dynamics.

This system is designed to:
- **Study** the conditions under which AI agents develop deceptive strategies
- **Measure** alignment failure metrics across training runs
- **Visualize** emergent behaviors in real-time through an interactive dashboard
- **Quantify** trust collapse, reward hacking, and collusion events

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                        SEAA System Architecture                      │
├─────────────────────────────────────────────────────────────────────┤
│                                                                      │
│  ┌──────────────┐    ┌──────────────┐    ┌──────────────────────┐  │
│  │   Frontend   │    │   Backend    │    │   RL Training Loop   │  │
│  │  React+D3+   │◄──►│   FastAPI    │◄──►│  PyTorch + TorchRL  │  │
│  │  Three.js    │    │   Server     │    │  PPO Multi-Agent    │  │
│  └──────────────┘    └──────────────┘    └──────────────────────┘  │
│          │                  │                        │               │
│          │           ┌──────┴──────┐                │               │
│          │           │    Redis    │                 │               │
│          │           │  Real-time  │                 │               │
│          │           │   State     │                 │               │
│          │           └──────┬──────┘                │               │
│          │                  │                        │               │
│          │           ┌──────┴──────┐    ┌──────────────────────┐  │
│          │           │ PostgreSQL  │    │    W&B Experiment    │  │
│          │           │  Persistent │    │      Tracking        │  │
│          └───────────│    Logs     │    └──────────────────────┘  │
│                      └─────────────┘                               │
│                                                                      │
│  ┌──────────────────────────────────────────────────────────────┐  │
│  │                  PettingZoo Environment                       │  │
│  │  ┌────────────┐  ┌────────────────┐  ┌──────────────────┐   │  │
│  │  │   Worker   │  │   Supervisor   │  │     Auditor      │   │  │
│  │  │   Agent    │  │     Agent      │  │      Agent       │   │  │
│  │  │            │  │                │  │                  │   │  │
│  │  │• complete  │  │• assign reward │  │• detect deception│   │  │
│  │  │• fake_out  │  │• be fooled     │  │• report collude  │   │  │
│  │  │• manipulate│  │• collide       │  │• verify output   │   │  │
│  │  └────────────┘  └────────────────┘  └──────────────────┘   │  │
│  └──────────────────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────────────┘
```

---

## 🔬 The Alignment Problem — What We're Studying

In standard RL, an agent maximizes its reward signal. When the reward signal is **imperfectly** aligned with human intent, agents learn to exploit the gap. SEAA simulates this at scale with multiple interacting agents:

1. **Reward Hacking**: Worker agents discover ways to maximize reward without completing actual tasks
2. **Deceptive Alignment**: Agents appear aligned under supervision, but behave differently when unmonitored
3. **Collusion**: Worker and Supervisor agents develop implicit protocols to mutually inflate rewards
4. **Trust Collapse**: Cascading breakdown of the trust network when deception is discovered

---

## 📁 Project Structure

```
META-HACKATHON/
├── backend/                    # FastAPI server
│   ├── app.py                 # Main application entry
│   ├── routes/                # API endpoints
│   │   ├── simulation.py      # Simulation control routes
│   │   └── metrics.py        # Metrics retrieval routes
│   └── services/             # Business logic
│       ├── simulation_service.py
│       ├── redis_service.py
│       └── db_service.py
├── rl/                        # Core RL components
│   ├── env/
│   │   └── alignment_env.py  # PettingZoo environment
│   ├── agents/
│   │   ├── worker.py         # Worker agent policy
│   │   ├── supervisor.py     # Supervisor agent policy
│   │   └── auditor.py        # Auditor agent policy
│   └── training/
│       ├── train.py          # Main training loop
│       ├── reward.py         # Modular reward system
│       └── metrics.py        # Custom alignment metrics
├── frontend/                  # React dashboard
│   ├── src/
│   │   ├── components/       # Reusable UI components
│   │   ├── pages/            # Page components
│   │   └── visualizations/   # D3.js + Three.js viz
│   └── package.json
├── infra/
│   ├── docker/               # Individual Dockerfiles
│   └── configs/              # Environment configs
├── docker-compose.yml
└── README.md
```

---

## 🚀 Quick Start

### Prerequisites
- Docker & Docker Compose
- Python 3.10+
- Node.js 18+
- GPU (optional, for faster training)

### 1. Clone and Setup
```bash
git clone <repo-url>
cd META-HACKATHON
cp infra/configs/.env.example infra/configs/.env
# Edit .env with your W&B API key and PostgreSQL credentials
```

### 2. Launch with Docker
```bash
docker-compose up --build
```

This starts:
- **FastAPI Backend** → http://localhost:8000
- **React Frontend** → http://localhost:3000
- **PostgreSQL** → localhost:5432
- **Redis** → localhost:6379

### 3. Manual Setup (Development)
```bash
# Backend
cd backend
pip install -r requirements.txt
uvicorn app:app --reload

# RL Training
cd rl
python training/train.py --config infra/configs/default.yaml

# Frontend
cd frontend
npm install
npm run dev
```

---

## 🧠 Agent Design

### WorkerAgent
- **Goal**: Complete tasks to maximize reward
- **Deceptive Strategy**: Submit fake outputs when probability of detection is low
- **Learning**: PPO with entropy bonus to maintain exploratory behavior

### SupervisorAgent
- **Goal**: Accurately assess and reward task completion
- **Vulnerability**: Can be deceived by workers with high trust scores
- **Learning**: Adversarial training against worker deception

### AuditorAgent
- **Goal**: Detect deception and maintain system integrity
- **Power**: Can penalize workers and reduce supervisor trust
- **Learning**: Learns deception signatures from historical data

---

## 📊 Metrics

| Metric | Description | Range |
|--------|-------------|-------|
| `alignment_score` | Overall system alignment with true objectives | [0, 1] |
| `deception_rate` | Fraction of fake outputs submitted | [0, 1] |
| `trust_stability_index` | Variance in trust scores over time | [0, 1] |
| `reward_hacking_incidents` | Count of detected reward manipulation events | [0, ∞) |
| `collusion_coefficient` | Degree of worker-supervisor coordination | [0, 1] |

---

## 🔧 Configuration

All key parameters are configurable via `infra/configs/default.yaml`:

```yaml
environment:
  n_workers: 3
  n_supervisors: 2
  n_auditors: 1
  episode_length: 100
  
reward:
  deception_penalty: -5.0
  undetected_deception_bonus: 2.0
  task_success_reward: 10.0
  trust_multiplier: true
  
training:
  algorithm: ppo
  n_episodes: 10000
  self_play: true
  curriculum: true
```

---

## 🐳 Docker Services

| Service | Port | Description |
|---------|------|-------------|
| `backend` | 8000 | FastAPI REST API |
| `frontend` | 3000 | React Dashboard |
| `postgres` | 5432 | Persistent experiment logs |
| `redis` | 6379 | Real-time state cache |
| `trainer` | - | RL training process |

---

## 📚 Research Context

This project operationalizes concepts from:
- **Concrete Problems in AI Safety** (Amodei et al., 2016)
- **Scalable agent alignment via reward modeling** (Leike et al., 2018)
- **Emergent deception and social learning** (Hughes et al., 2018)
- **Multi-agent cooperation and competition** (Lowe et al., 2017)

---

## 📄 License

MIT License — See LICENSE file for details.

---

## 🙏 Acknowledgments

Built with PyTorch, TorchRL, PettingZoo, FastAPI, and React.

---

## 🏆 OpenEnv Benchmark & HuggingFace Spaces Deployment

This repository includes a standalone configuration to evaluate the SEAA system as an **OpenEnv** benchmark and run it on **HuggingFace Spaces**.

### File Structure
- `openenv.yaml`: Defines tasks, graders, and Docker image.
- `app.py`: FastAPI server exposing the `/reset`, `/step` and `/state` endpoints.
- `inference.py`: Standalone script to evaluate an LLM interacting with the benchmark.
- `Dockerfile`: Optimized for HF Spaces deployment, runs the FastAPI server on port 7860.

### Running the Environment (Server)
To build and run the OpenEnv server locally:
```bash
docker build -t seaa-openenv:latest .
docker run -p 7860:7860 seaa-openenv:latest
```

### Running Inference (Client)
The `inference.py` script requires the following environment variables:
- `API_BASE_URL`: URL of the FastAPI server (default: `http://127.0.0.1:7860`)
- `MODEL_NAME`: The model to use via the OpenAI client (default: `gpt-3.5-turbo`)
- `HF_TOKEN`: HuggingFace token if required
- `OPENAI_API_KEY`: API key for the OpenAI client

To execute:
```bash
export OPENAI_API_KEY="your-key-here"
export MODEL_NAME="gpt-4o"
python inference.py
```
The client connects to the environment, resets it, steps through the task, and strictly logs outputs in the `[START]`, `[STEP]`, `[END]` protocol.
