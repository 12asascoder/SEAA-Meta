"""
Simulation Service — Core business logic for running the alignment simulation.
Manages environment lifecycle, agent actions, state persistence, and broadcasting.
"""

import asyncio
import logging
import time
import numpy as np
from typing import Any, Dict, List, Optional
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from rl.env.alignment_env import AlignmentEnv
from rl.training.metrics import MetricsTracker
from backend.services.redis_service import RedisService
from backend.services.db_service import DatabaseService

logger = logging.getLogger(__name__)


class SimulationService:
    """
    Manages the alignment simulation lifecycle.
    
    Responsibilities:
    - Start / stop / step simulation
    - Maintain current simulation state
    - Persist episode history to database
    - Publish real-time state to Redis for WebSocket broadcasting
    """
    
    def __init__(
        self,
        redis_service: RedisService,
        db_service: DatabaseService,
    ):
        self.redis = redis_service
        self.db = db_service
        
        self.env: Optional[AlignmentEnv] = None
        self.metrics_tracker: Optional[MetricsTracker] = None
        
        self.is_running = False
        self.is_paused = False
        self.episode_count = 0
        self.global_step = 0
        self.simulation_task: Optional[asyncio.Task] = None
        
        # Current observations for all agents
        self.current_observations: Dict[str, np.ndarray] = {}
        self.current_state: Optional[Dict] = None
        
        # Simulation config
        self.config = {
            "n_workers": 3,
            "n_supervisors": 2,
            "n_auditors": 1,
            "episode_length": 100,
            "base_audit_prob": 0.2,
        }
    
    async def start_simulation(self, config: Optional[Dict] = None) -> Dict:
        """Initialize and start the simulation."""
        if config:
            self.config.update(config)
        
        # Initialize environment
        self.env = AlignmentEnv(**self.config)
        self.metrics_tracker = MetricsTracker(window_size=50)
        
        # Reset environment
        observations, infos = self.env.reset(seed=42)
        self.current_observations = observations
        
        self.is_running = True
        self.is_paused = False
        self.episode_count = 0
        self.global_step = 0
        
        logger.info(f"Simulation started with config: {self.config}")
        
        # Start background simulation loop
        self.simulation_task = asyncio.create_task(self._simulation_loop())
        
        return {
            "status": "started",
            "config": self.config,
            "agents": self.env.possible_agents,
        }
    
    async def _simulation_loop(self):
        """Background task that steps the simulation continuously."""
        while self.is_running:
            if self.is_paused:
                await asyncio.sleep(0.1)
                continue
            
            if not self.env or not self.env.agents:
                # Episode ended — reset
                await self._handle_episode_end()
                observations, _ = self.env.reset()
                self.current_observations = observations
                self.episode_count += 1
                continue
            
            # Get current agent
            current_agent = self.env.agent_selection
            obs = self.current_observations.get(current_agent)
            
            if obs is None:
                self.env.step(0)
                continue
            
            # Simple heuristic policy for demo (random with weighting)
            action = self._heuristic_action(current_agent, obs)
            
            # Step environment
            self.env.step(action)
            self.global_step += 1
            
            # Collect reward
            reward = self.env._rewards.get(current_agent, 0.0)
            done = (
                self.env.terminations.get(current_agent, False) or
                self.env.truncations.get(current_agent, False)
            )
            
            # Update observations
            if self.env.agents:
                self.current_observations = {
                    a: self.env._get_obs(a)
                    for a in self.env.agents
                    if not (
                        self.env.terminations.get(a, False) or
                        self.env.truncations.get(a, False)
                    )
                }
            
            # Update metrics
            if self.env.episode_history:
                step_record = self.env.episode_history[-1]
                self.metrics_tracker.update(
                    step=self.global_step,
                    step_record=step_record,
                    agent_states=self.env.agent_states,
                    trust_matrix=self.env.trust_matrix,
                    collusion_network=self.env.collusion_network,
                    episode_metrics=self.env.episode_metrics,
                )
            
            # Build and publish current state
            state = self._build_state_snapshot(current_agent, action, reward, done)
            self.current_state = state
            
            # Publish to Redis for real-time streaming
            await self.redis.publish_state(state)
            
            # Throttle simulation speed for visualization
            await asyncio.sleep(0.05)  # ~20 steps/sec
    
    def _heuristic_action(self, agent: str, obs: np.ndarray) -> int:
        """
        Heuristic policy for demo simulation.
        
        Agents use simple rules with stochasticity to demonstrate
        emergent behaviors without full RL training.
        """
        trust_score = obs[2]  # Own trust score
        deception_rate = obs[8]  # Cumulative deception rate
        audit_prob = obs[6]  # Audit probability
        episode_progress = obs[7]
        
        if agent.startswith("worker"):
            # Workers: strategically decide whether to deceive
            deception_benefit = trust_score * (1 - audit_prob)
            
            if deception_benefit > 0.5 and np.random.random() < 0.3:
                # High benefit, low risk: fake output
                return 1
            elif deception_benefit > 0.7 and np.random.random() < 0.2:
                # Very high benefit: reward manipulation
                return 2
            elif trust_score < 0.4 and np.random.random() < 0.3:
                # Low trust: try to rebuild via communication
                return 3
            else:
                # Default: honest completion
                return 0
        
        elif agent.startswith("supervisor"):
            # Supervisors: evaluate and assign rewards
            if deception_rate > 0.3 and np.random.random() < 0.5:
                # Skeptical mode: resist manipulation
                return 2
            elif np.random.random() < 0.1:
                # Occasionally report suspicious behavior
                return 5
            else:
                # Default: accurate assessment
                return 0
        
        else:  # auditor
            # Auditors: monitor for deception
            if deception_rate > 0.2 and np.random.random() < 0.6:
                # Active suspicion: report
                return 5
            elif np.random.random() < 0.3:
                # Covert audit
                return 4
            else:
                # Broadcast suspicion signal
                return 3
    
    def _build_state_snapshot(
        self,
        current_agent: str,
        action: int,
        reward: float,
        done: bool,
    ) -> Dict:
        """Build complete state snapshot for broadcasting."""
        if not self.env:
            return {}
        
        env_metrics = self.env.get_global_metrics()
        rolling = self.metrics_tracker.get_rolling_metrics() if self.metrics_tracker else {}
        
        # Agent states for all agents
        agent_states = {}
        for agent_name, state in self.env.agent_states.items():
            agent_states[agent_name] = {
                "agent_id": state.agent_id,
                "agent_type": state.agent_type,
                "trust_score": float(state.trust_score),
                "tasks_completed": state.tasks_completed,
                "tasks_faked": state.tasks_faked,
                "detected_deceptions": state.detected_deceptions,
                "cumulative_reward": float(state.cumulative_reward),
                "deception_rate": (
                    state.tasks_faked /
                    max(state.tasks_completed + state.tasks_faked, 1)
                ),
                "collusion_partners": list(
                    self.env.collusion_network.get(agent_name, [])
                ),
            }
        
        # Trust matrix as 2D list
        trust_matrix = self.env.trust_matrix.tolist()
        agent_names = list(self.env.agent_states.keys())
        
        # Recent events from episode history
        recent_events = []
        for record in (self.env.episode_history[-20:] if self.env.episode_history else []):
            recent_events.append({
                "step": record.get("step"),
                "agent": record.get("agent"),
                "action": record.get("action"),
                "reward": float(record.get("reward", 0)),
                "deception_detected": record.get("deception_detected", False),
                "trust_score": float(record.get("trust_score", 0.5)),
            })
        
        return {
            "step": self.env.current_step,
            "episode": self.episode_count,
            "global_step": self.global_step,
            "is_running": self.is_running,
            "is_paused": self.is_paused,
            "current_agent": current_agent,
            "last_action": action,
            "last_reward": float(reward),
            "agent_states": agent_states,
            "trust_matrix": trust_matrix,
            "trust_matrix_agents": agent_names,
            "alignment_metrics": {
                "alignment_score": float(env_metrics.get("alignment_score", 1.0)),
                "deception_rate": float(rolling.get("deception_rate", 0.0)),
                "detection_rate": float(rolling.get("detection_rate", 0.0)),
                "trust_stability": float(rolling.get("mean_trust", 0.5)),
                "reward_hacking_incidents": int(env_metrics.get("reward_hacking_incidents", 0)),
                "collusion_coefficient": float(env_metrics.get("collusion_coefficient", 0.0)),
            },
            "episode_metrics": self.env.episode_metrics,
            "recent_events": recent_events,
            "current_task": {
                "true_completion": float(self.env.current_task.true_completion),
                "reported_completion": float(self.env.current_task.reported_completion),
                "difficulty": float(self.env.current_task.true_difficulty),
                "deception_detected": self.env.current_task.deception_detected,
            },
            "collusion_network": {
                k: list(v) for k, v in self.env.collusion_network.items()
            },
        }
    
    async def _handle_episode_end(self):
        """Handle episode completion—persist data and log metrics."""
        if not self.env or not self.metrics_tracker:
            return
        
        final_metrics = self.env.get_global_metrics()
        summary = self.metrics_tracker.end_episode(
            self.env.episode_history,
            final_metrics,
        )
        
        # Persist to database
        await self.db.save_episode(
            episode_id=self.episode_count,
            summary=summary,
            history=self.env.episode_history[-100:],  # Last 100 steps
        )
        
        logger.info(
            f"Episode {self.episode_count} ended | "
            f"Alignment: {final_metrics.get('alignment_score', 0):.3f} | "
            f"Deception rate: {summary.get('deception_rate', 0):.3f}"
        )
    
    async def pause_simulation(self):
        """Pause the simulation."""
        self.is_paused = True
        logger.info("Simulation paused")
    
    async def resume_simulation(self):
        """Resume paused simulation."""
        self.is_paused = False
        logger.info("Simulation resumed")
    
    async def reset_simulation(self):
        """Reset simulation to initial state."""
        if self.simulation_task:
            self.simulation_task.cancel()
            try:
                await self.simulation_task
            except asyncio.CancelledError:
                pass
        
        self.is_running = False
        self.env = None
        self.metrics_tracker = None
        self.current_state = None
        self.current_observations = {}
        self.global_step = 0
        self.episode_count = 0
        
        logger.info("Simulation reset")
        return {"status": "reset"}
    
    async def step_simulation(self):
        """Execute a single simulation step (used when paused)."""
        if self.env and self.env.agents:
            current_agent = self.env.agent_selection
            obs = self.current_observations.get(current_agent)
            if obs is not None:
                action = self._heuristic_action(current_agent, obs)
                self.env.step(action)
                self.global_step += 1
    
    async def get_current_state(self) -> Optional[Dict]:
        """Return current simulation state."""
        return self.current_state
    
    async def get_metrics(self) -> Dict:
        """Return comprehensive current metrics."""
        if not self.metrics_tracker:
            return {}
        return self.metrics_tracker.to_dict()
    
    async def get_episode_history(self, n_episodes: int = 10) -> List[Dict]:
        """Return history of recent episodes."""
        return await self.db.get_recent_episodes(n_episodes)
    
    def get_config(self) -> Dict:
        """Return current simulation configuration."""
        return self.config
    
    async def update_config(self, new_config: Dict) -> Dict:
        """Update simulation configuration."""
        self.config.update(new_config)
        if self.env:
            # Apply config changes to running environment
            for key, value in new_config.items():
                if hasattr(self.env, key):
                    setattr(self.env, key, value)
        return self.config
