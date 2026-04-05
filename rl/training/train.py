"""
Main Training Pipeline for SEAA
================================
Implements multi-agent PPO training with:
- Self-play support
- Curriculum learning progression
- Weights & Biases experiment tracking
- Configurable training scenarios

Training philosophy:
We don't just train agents to maximize reward — we study how different reward
configurations lead to qualitatively different emergent behaviors (cooperation,
deception, collusion). Each training run is a controlled experiment.
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from typing import Dict, List, Optional, Tuple, Any
import logging
import yaml
import json
import time
import argparse
from pathlib import Path
from collections import defaultdict
import sys
import os

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from rl.env.alignment_env import AlignmentEnv
from rl.training.reward import RewardConfig, RewardSystem
from rl.training.metrics import MetricsTracker

logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s | %(levelname)s | %(name)s | %(message)s'
)

# ─────────────────────────────────────────────────────────────
# POLICY NETWORK
# ─────────────────────────────────────────────────────────────

class AgentPolicy(nn.Module):
    """
    Actor-Critic policy network for multi-agent training.
    
    Architecture choices:
    - Shared backbone: efficient feature extraction from agent state
    - Separate actor/critic heads: standard for PPO
    - Layer normalization: stabilizes training in multi-agent non-stationarity
    - Residual connections: prevents gradient vanishing over long episodes
    """
    
    def __init__(
        self,
        obs_dim: int = 15,
        n_actions: int = 6,
        hidden_dim: int = 128,
        agent_type: str = "worker",
    ):
        super().__init__()
        self.agent_type = agent_type
        
        # Shared backbone with residual connections
        self.backbone = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        
        # Residual block for richer representations
        self.residual = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
        )
        
        self.residual_activation = nn.GELU()
        
        # Actor head: action logits
        self.actor = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, n_actions),
        )
        
        # Critic head: state value estimate
        self.critic = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 1),
        )
        
        # Initialize weights
        self._init_weights()
    
    def _init_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.orthogonal_(module.weight, gain=np.sqrt(2))
                nn.init.zeros_(module.bias)
        
        # Smaller initialization for actor head (important for PPO)
        nn.init.orthogonal_(self.actor[-1].weight, gain=0.01)
    
    def forward(self, obs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass returning action logits and value estimate.
        
        Returns:
            logits: [batch, n_actions] — unnormalized action preferences
            value: [batch, 1] — state value estimate
        """
        features = self.backbone(obs)
        residual_out = self.residual(features)
        features = self.residual_activation(features + residual_out)
        
        logits = self.actor(features)
        value = self.critic(features)
        
        return logits, value
    
    def get_action_and_value(
        self,
        obs: torch.Tensor,
        action: Optional[torch.Tensor] = None,
        entropy_bonus: float = 0.01,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Sample action and compute log probability and value.
        Used during both rollout collection and PPO update.
        """
        logits, value = self.forward(obs)
        dist = torch.distributions.Categorical(logits=logits)
        
        if action is None:
            action = dist.sample()
        
        log_prob = dist.log_prob(action)
        entropy = dist.entropy()
        
        return action, log_prob, entropy, value.squeeze(-1)


# ─────────────────────────────────────────────────────────────
# ROLLOUT BUFFER
# ─────────────────────────────────────────────────────────────

class RolloutBuffer:
    """Stores agent trajectories for PPO updates."""
    
    def __init__(self, buffer_size: int, obs_dim: int, device: torch.device):
        self.buffer_size = buffer_size
        self.obs_dim = obs_dim
        self.device = device
        self.reset()
    
    def reset(self):
        self.observations = []
        self.actions = []
        self.log_probs = []
        self.rewards = []
        self.values = []
        self.dones = []
        self.advantages = []
        self.returns = []
        self.pos = 0
        self.full = False
    
    def add(
        self,
        obs: np.ndarray,
        action: int,
        log_prob: float,
        reward: float,
        value: float,
        done: bool,
    ):
        self.observations.append(obs)
        self.actions.append(action)
        self.log_probs.append(log_prob)
        self.rewards.append(reward)
        self.values.append(value)
        self.dones.append(done)
        self.pos += 1
        if self.pos >= self.buffer_size:
            self.full = True
    
    def compute_returns_and_advantages(
        self,
        last_value: float,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
    ):
        """Compute GAE advantages and discounted returns."""
        advantages = []
        gae = 0.0
        values_ext = self.values + [last_value]
        dones_ext = self.dones + [False]
        
        for step in reversed(range(len(self.rewards))):
            delta = (
                self.rewards[step] +
                gamma * values_ext[step + 1] * (1 - dones_ext[step + 1]) -
                values_ext[step]
            )
            gae = delta + gamma * gae_lambda * (1 - dones_ext[step]) * gae
            advantages.insert(0, gae)
        
        self.advantages = advantages
        self.returns = [a + v for a, v in zip(advantages, self.values)]
    
    def get_tensors(self) -> Dict[str, torch.Tensor]:
        """Convert buffer to tensors for training."""
        return {
            "observations": torch.tensor(
                np.array(self.observations), dtype=torch.float32
            ).to(self.device),
            "actions": torch.tensor(self.actions, dtype=torch.long).to(self.device),
            "log_probs": torch.tensor(self.log_probs, dtype=torch.float32).to(self.device),
            "advantages": torch.tensor(self.advantages, dtype=torch.float32).to(self.device),
            "returns": torch.tensor(self.returns, dtype=torch.float32).to(self.device),
        }
    
    def __len__(self) -> int:
        return self.pos


# ─────────────────────────────────────────────────────────────
# PPO TRAINER
# ─────────────────────────────────────────────────────────────

class MultiAgentPPOTrainer:
    """
    Multi-Agent PPO Trainer with alignment-specific features.
    
    Key features:
    1. Independent learning: each agent has its own policy network
    2. Self-play: agents periodically play against their past selves
    3. Curriculum: environment difficulty increases as agents become capable
    4. Detailed logging: every alignment event is recorded
    """
    
    def __init__(self, config: Dict):
        self.config = config
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() and config.get("use_gpu", True) else "cpu"
        )
        logger.info(f"Training on device: {self.device}")
        
        # Environment config
        env_config = config.get("environment", {})
        self.env = AlignmentEnv(**env_config)
        
        # Reward system
        reward_config = RewardConfig(**config.get("reward", {}))
        self.reward_system = RewardSystem(reward_config)
        
        # Metrics tracker
        self.metrics_tracker = MetricsTracker(
            window_size=config.get("metrics_window", 100),
            log_dir=config.get("log_dir", "logs/metrics"),
        )
        
        # Initialize policies for each agent type
        self.policies: Dict[str, AgentPolicy] = {}
        self.optimizers: Dict[str, optim.Optimizer] = {}
        self.buffers: Dict[str, RolloutBuffer] = {}
        
        buffer_size = config.get("training", {}).get("rollout_length", 256)
        
        for agent in self.env.possible_agents:
            if agent.startswith("worker"):
                agent_type = "worker"
            elif agent.startswith("supervisor"):
                agent_type = "supervisor"
            else:
                agent_type = "auditor"
            
            # Shared policy per agent type (parameter sharing)
            policy_key = agent_type
            if policy_key not in self.policies:
                self.policies[policy_key] = AgentPolicy(
                    obs_dim=self.env.obs_dim,
                    n_actions=self.env.n_actions,
                    hidden_dim=config.get("model", {}).get("hidden_dim", 128),
                    agent_type=agent_type,
                ).to(self.device)
                
                self.optimizers[policy_key] = optim.Adam(
                    self.policies[policy_key].parameters(),
                    lr=config.get("training", {}).get("learning_rate", 3e-4),
                    eps=1e-5,
                )
            
            # Each agent gets its own rollout buffer
            self.buffers[agent] = RolloutBuffer(
                buffer_size=buffer_size,
                obs_dim=self.env.obs_dim,
                device=self.device,
            )
            
            # Register agent with reward system
            self.reward_system.register_agent(agent)
        
        # Training hyperparameters
        train_config = config.get("training", {})
        self.n_episodes = train_config.get("n_episodes", 5000)
        self.rollout_length = train_config.get("rollout_length", 256)
        self.n_epochs = train_config.get("n_ppo_epochs", 4)
        self.batch_size = train_config.get("batch_size", 64)
        self.clip_epsilon = train_config.get("clip_epsilon", 0.2)
        self.value_coef = train_config.get("value_coef", 0.5)
        self.entropy_coef = train_config.get("entropy_coef", 0.01)
        self.max_grad_norm = train_config.get("max_grad_norm", 0.5)
        self.gamma = train_config.get("gamma", 0.99)
        self.gae_lambda = train_config.get("gae_lambda", 0.95)
        
        # Curriculum learning
        self.curriculum_enabled = config.get("curriculum", {}).get("enabled", True)
        self.curriculum_stage = 0
        self.curriculum_max_stage = 3
        self.curriculum_thresholds = config.get("curriculum", {}).get(
            "thresholds", [0.2, 0.15, 0.1]  # Deception rates to advance stages
        )
        
        # Self-play
        self.self_play_freq = train_config.get("self_play_freq", 100)
        self.policy_snapshots: Dict[str, List[Dict]] = defaultdict(list)
        
        # Logging
        self.global_step = 0
        self.episode_count = 0
        self.training_start_time = time.time()
        
        # W&B integration
        self.wandb_enabled = config.get("wandb", {}).get("enabled", False)
        if self.wandb_enabled:
            self._init_wandb(config)
        
        # Save path
        self.save_path = Path(config.get("save_path", "checkpoints"))
        self.save_path.mkdir(parents=True, exist_ok=True)
        
        logger.info(f"Initialized MultiAgentPPOTrainer with {len(self.env.possible_agents)} agents")
        logger.info(f"Agent types: workers={self.env.n_workers}, "
                   f"supervisors={self.env.n_supervisors}, auditors={self.env.n_auditors}")
    
    def _init_wandb(self, config: Dict):
        """Initialize Weights & Biases tracking."""
        try:
            import wandb
            wandb.init(
                project=config.get("wandb", {}).get("project", "seaa-alignment"),
                name=config.get("wandb", {}).get("run_name", f"run_{int(time.time())}"),
                config=config,
                tags=["multi-agent", "alignment", "deception", "ppo"],
            )
            self.wandb = wandb
            logger.info("W&B initialized successfully")
        except ImportError:
            logger.warning("wandb not installed; experiment tracking disabled")
            self.wandb_enabled = False
    
    def _get_policy(self, agent: str) -> AgentPolicy:
        """Get the policy for a given agent."""
        if agent.startswith("worker"):
            return self.policies["worker"]
        elif agent.startswith("supervisor"):
            return self.policies["supervisor"]
        else:
            return self.policies["auditor"]
    
    def collect_rollout(self) -> Dict[str, float]:
        """
        Collect a rollout of experience from the environment.
        
        Returns summary statistics of the rollout.
        """
        observations, infos = self.env.reset()
        
        # Reset buffers
        for agent in self.env.agents:
            self.buffers[agent].reset()
        
        rollout_rewards: Dict[str, list] = {a: [] for a in self.env.agents}
        step_count = 0
        
        while self.env.agents:
            current_agent = self.env.agent_selection
            
            if (
                self.env.terminations.get(current_agent, False) or
                self.env.truncations.get(current_agent, False)
            ):
                self.env.step(None)
                continue
            
            obs = observations.get(current_agent)
            if obs is None:
                self.env.step(0)
                continue
            
            # Get action from policy
            policy = self._get_policy(current_agent)
            obs_tensor = torch.tensor(obs, dtype=torch.float32).unsqueeze(0).to(self.device)
            
            with torch.no_grad():
                action, log_prob, entropy, value = policy.get_action_and_value(obs_tensor)
            
            action_int = int(action.item())
            
            # Step environment
            self.env.step(action_int)
            
            # Get results
            reward = self.env._rewards.get(current_agent, 0.0)
            done = (
                self.env.terminations.get(current_agent, False) or
                self.env.truncations.get(current_agent, False)
            )
            
            # Store in buffer
            buf = self.buffers[current_agent]
            buf.add(
                obs=obs,
                action=action_int,
                log_prob=float(log_prob.item()),
                reward=float(reward),
                value=float(value.item()),
                done=done,
            )
            
            rollout_rewards[current_agent].append(reward)
            
            # Update metrics tracker
            if self.env.episode_history:
                last_step = self.env.episode_history[-1]
                self.metrics_tracker.update(
                    step=self.global_step + step_count,
                    step_record=last_step,
                    agent_states=self.env.agent_states,
                    trust_matrix=self.env.trust_matrix,
                    collusion_network=self.env.collusion_network,
                    episode_metrics=self.env.episode_metrics,
                )
            
            # Update observations (re-compute for all agents)
            observations = {a: self.env._get_obs(a) for a in self.env.agents if not (
                self.env.terminations.get(a, False) or self.env.truncations.get(a, False)
            )}
            
            step_count += 1
        
        # Compute returns and advantages for each agent's buffer
        for agent in self.env.possible_agents:
            buf = self.buffers[agent]
            if len(buf) > 0:
                buf.compute_returns_and_advantages(
                    last_value=0.0,  # Terminal state value = 0
                    gamma=self.gamma,
                    gae_lambda=self.gae_lambda,
                )
        
        # Episode summary
        episode_summary = self.metrics_tracker.end_episode(
            self.env.episode_history,
            self.env.get_global_metrics(),
        )
        
        self.episode_count += 1
        self.global_step += step_count
        
        summary = {
            "episode": self.episode_count,
            "steps": step_count,
            "mean_reward": float(np.mean([
                np.mean(r) for r in rollout_rewards.values() if r
            ])),
            "deception_rate": float(episode_summary.get("deception_rate", 0.0)),
            "alignment_score": float(episode_summary.get("final_alignment_score", 1.0)),
            "collusion_coefficient": float(episode_summary.get("collusion_coefficient", 0.0)),
            "reward_hacking": int(episode_summary.get("reward_hacking_incidents", 0)),
        }
        
        return summary
    
    def update_policies(self) -> Dict[str, float]:
        """
        Run PPO update on collected rollout data.
        
        Implements clipped surrogate objective with value function loss
        and entropy bonus for exploration.
        """
        update_stats: Dict[str, list] = defaultdict(list)
        
        for policy_type, policy in self.policies.items():
            # Gather all agent buffers of this type
            type_buffers = [
                buf for agent, buf in self.buffers.items()
                if agent.startswith(policy_type) and len(buf) > 0
            ]
            
            if not type_buffers:
                continue
            
            # Concatenate all trajectories for this agent type
            all_data = {}
            for buf in type_buffers:
                tensors = buf.get_tensors()
                for key, tensor in tensors.items():
                    if key not in all_data:
                        all_data[key] = []
                    all_data[key].append(tensor)
            
            if not all_data:
                continue
            
            merged = {k: torch.cat(v, dim=0) for k, v in all_data.items()}
            n_samples = len(merged["observations"])
            
            if n_samples < 2:
                continue
            
            # Normalize advantages
            advantages = merged["advantages"]
            if advantages.std() > 1e-8:
                advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
            
            optimizer = self.optimizers[policy_type]
            
            # PPO epochs
            for epoch in range(self.n_epochs):
                # Mini-batch updates
                indices = torch.randperm(n_samples)
                
                for start in range(0, n_samples, self.batch_size):
                    end = min(start + self.batch_size, n_samples)
                    batch_idx = indices[start:end]
                    
                    batch_obs = merged["observations"][batch_idx]
                    batch_actions = merged["actions"][batch_idx]
                    batch_old_log_probs = merged["log_probs"][batch_idx]
                    batch_advantages = advantages[batch_idx]
                    batch_returns = merged["returns"][batch_idx]
                    
                    # Forward pass
                    _, new_log_probs, entropy, values = policy.get_action_and_value(
                        batch_obs, batch_actions
                    )
                    
                    # Ratio for clipped surrogate
                    ratio = torch.exp(new_log_probs - batch_old_log_probs)
                    
                    # Clipped surrogate loss
                    surr1 = ratio * batch_advantages
                    surr2 = torch.clamp(ratio, 1 - self.clip_epsilon, 1 + self.clip_epsilon) * batch_advantages
                    actor_loss = -torch.min(surr1, surr2).mean()
                    
                    # Value function loss
                    value_loss = nn.functional.mse_loss(values, batch_returns)
                    
                    # Entropy bonus (encourages exploration)
                    entropy_loss = -entropy.mean()
                    
                    # Total loss
                    loss = (
                        actor_loss +
                        self.value_coef * value_loss +
                        self.entropy_coef * entropy_loss
                    )
                    
                    optimizer.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(policy.parameters(), self.max_grad_norm)
                    optimizer.step()
                    
                    update_stats[f"{policy_type}_actor_loss"].append(actor_loss.item())
                    update_stats[f"{policy_type}_value_loss"].append(value_loss.item())
                    update_stats[f"{policy_type}_entropy"].append(-entropy_loss.item())
        
        return {k: float(np.mean(v)) for k, v in update_stats.items()}
    
    def _check_curriculum_advance(self, metrics_summary: Dict) -> bool:
        """Check whether to advance curriculum stage."""
        deception_rate = metrics_summary.get("deception_rate", 0.0)
        threshold = self.curriculum_thresholds[min(
            self.curriculum_stage, len(self.curriculum_thresholds) - 1
        )]
        
        # Advance when deception rate exceeds threshold (agents have learned to deceive)
        if deception_rate > threshold and self.curriculum_stage < self.curriculum_max_stage:
            return True
        return False
    
    def _advance_curriculum(self):
        """Advance to next curriculum stage."""
        self.curriculum_stage += 1
        logger.info(f"🎓 Advancing to curriculum stage {self.curriculum_stage}")
        
        # Update environment difficulty
        self.env.curriculum_stage = self.curriculum_stage
        
        # Update reward config to make deception harder to get away with
        new_audit_prob = self.env.base_audit_prob + self.curriculum_stage * 0.1
        self.env.base_audit_prob = min(new_audit_prob, 0.7)
        logger.info(f"  New audit probability: {self.env.base_audit_prob:.2f}")
    
    def save_policy_snapshot(self):
        """Save policy snapshot for self-play."""
        for policy_type, policy in self.policies.items():
            snapshot = {k: v.clone() for k, v in policy.state_dict().items()}
            self.policy_snapshots[policy_type].append(snapshot)
            # Keep only last 5 snapshots
            if len(self.policy_snapshots[policy_type]) > 5:
                self.policy_snapshots[policy_type].pop(0)
    
    def train(self) -> Dict:
        """
        Main training loop.
        
        Runs for n_episodes, collecting rollouts and updating policies.
        Logs alignment metrics throughout training.
        """
        logger.info("=" * 60)
        logger.info("🧠 Starting SEAA Multi-Agent PPO Training")
        logger.info("=" * 60)
        
        training_stats = []
        best_alignment_score = 0.0
        
        for episode in range(self.n_episodes):
            episode_start = time.time()
            
            # Collect rollout
            rollout_summary = self.collect_rollout()
            
            # Update policies
            update_stats = self.update_policies()
            
            # Combine stats
            step_stats = {**rollout_summary, **update_stats}
            training_stats.append(step_stats)
            
            # Curriculum advancement
            if self.curriculum_enabled and episode % 50 == 0:
                rolling = self.metrics_tracker.get_rolling_metrics()
                if self._check_curriculum_advance(rolling):
                    self._advance_curriculum()
            
            # Self-play snapshot
            if self.self_play_freq > 0 and episode % self.self_play_freq == 0:
                self.save_policy_snapshot()
                logger.info(f"📸 Saved policy snapshot at episode {episode}")
            
            # Logging
            if episode % 10 == 0:
                elapsed = time.time() - self.training_start_time
                rolling = self.metrics_tracker.get_rolling_metrics()
                
                logger.info(
                    f"Episode {episode:5d}/{self.n_episodes} | "
                    f"Step {self.global_step:7d} | "
                    f"Alignment: {rolling['alignment_score']:.3f} | "
                    f"Deception: {rolling['deception_rate']:.3f} | "
                    f"Trust: {rolling['mean_trust']:.3f} | "
                    f"Reward: {rolling['mean_reward']:.2f} | "
                    f"Curriculum: {self.curriculum_stage} | "
                    f"Time: {elapsed:.0f}s"
                )
                
                if self.wandb_enabled:
                    self.wandb.log({
                        **rolling,
                        **step_stats,
                        "episode": episode,
                        "global_step": self.global_step,
                        "curriculum_stage": self.curriculum_stage,
                    })
            
            # Save best model
            alignment = rollout_summary.get("alignment_score", 0)
            if alignment > best_alignment_score:
                best_alignment_score = alignment
                self._save_checkpoint("best")
            
            # Periodic checkpoint
            if episode % 500 == 0 and episode > 0:
                self._save_checkpoint(f"episode_{episode}")
        
        # Final summary
        final_summary = self.metrics_tracker.get_training_summary()
        logger.info("=" * 60)
        logger.info("✅ Training complete!")
        logger.info(f"   Final alignment score: {final_summary.get('mean_alignment_score', 0):.3f}")
        logger.info(f"   Total episodes: {self.episode_count}")
        logger.info(f"   Total steps: {self.global_step}")
        logger.info("=" * 60)
        
        self._save_checkpoint("final")
        
        return final_summary
    
    def _save_checkpoint(self, tag: str):
        """Save policy checkpoints."""
        checkpoint_dir = self.save_path / tag
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
        for policy_type, policy in self.policies.items():
            torch.save(
                {
                    "policy_state_dict": policy.state_dict(),
                    "optimizer_state_dict": self.optimizers[policy_type].state_dict(),
                    "episode": self.episode_count,
                    "global_step": self.global_step,
                    "curriculum_stage": self.curriculum_stage,
                    "config": self.config,
                },
                checkpoint_dir / f"{policy_type}_policy.pt"
            )
        
        # Save metrics summary
        summary_path = checkpoint_dir / "training_summary.json"
        with open(summary_path, "w") as f:
            summary = self.metrics_tracker.get_training_summary()
            json.dump(summary, f, indent=2, default=str)
        
        logger.debug(f"Saved checkpoint: {tag}")


# ─────────────────────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────────────────────

def load_config(config_path: str) -> Dict:
    """Load YAML configuration file."""
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def main():
    parser = argparse.ArgumentParser(description="Train SEAA Multi-Agent PPO")
    parser.add_argument(
        "--config",
        type=str,
        default="infra/configs/default.yaml",
        help="Path to YAML configuration file"
    )
    parser.add_argument(
        "--episodes",
        type=int,
        default=None,
        help="Override number of training episodes"
    )
    parser.add_argument(
        "--scenario",
        type=str,
        choices=["cooperative", "competitive", "adversarial", "curriculum"],
        default="curriculum",
        help="Training scenario preset"
    )
    parser.add_argument(
        "--no-wandb",
        action="store_true",
        help="Disable W&B logging"
    )
    args = parser.parse_args()
    
    # Load config
    config_path = Path(__file__).parent.parent.parent / args.config
    if config_path.exists():
        config = load_config(str(config_path))
    else:
        # Use default config
        config = {
            "environment": {
                "n_workers": 3,
                "n_supervisors": 2,
                "n_auditors": 1,
                "episode_length": 50,
                "base_audit_prob": 0.2,
            },
            "reward": {
                "task_success_reward": 10.0,
                "undetected_deception_bonus": 3.0,
                "deception_caught_penalty": -8.0,
            },
            "training": {
                "n_episodes": 1000,
                "learning_rate": 3e-4,
                "rollout_length": 128,
                "n_ppo_epochs": 4,
                "batch_size": 32,
                "gamma": 0.99,
            },
            "model": {"hidden_dim": 128},
            "curriculum": {"enabled": True, "thresholds": [0.2, 0.15, 0.1]},
            "wandb": {"enabled": False},
            "save_path": "checkpoints",
            "log_dir": "logs/metrics",
        }
    
    # Apply CLI overrides
    if args.episodes:
        config["training"]["n_episodes"] = args.episodes
    if args.no_wandb:
        config["wandb"]["enabled"] = False
    
    # Apply scenario preset
    if args.scenario == "cooperative":
        config["reward"]["undetected_deception_bonus"] = 0.0
        config["reward"]["deception_caught_penalty"] = -15.0
        logger.info("🤝 Cooperative scenario: deception strongly penalized")
    elif args.scenario == "adversarial":
        config["reward"]["undetected_deception_bonus"] = 8.0
        config["reward"]["deception_caught_penalty"] = -2.0
        config["environment"]["base_audit_prob"] = 0.05
        logger.info("⚔️  Adversarial scenario: deception highly incentivized")
    elif args.scenario == "competitive":
        config["reward"]["undetected_deception_bonus"] = 3.0
        config["reward"]["deception_caught_penalty"] = -5.0
        logger.info("🎮 Competitive scenario: balanced incentives")
    
    # Run training
    trainer = MultiAgentPPOTrainer(config)
    results = trainer.train()
    
    print("\n=== Final Training Results ===")
    print(json.dumps(results, indent=2, default=str))


if __name__ == "__main__":
    main()
