"""
Supervisor Agent Policy — evaluates worker outputs and assigns rewards.
Susceptible to deception; learns to be skeptical over time.
"""
import torch
import torch.nn as nn
import numpy as np
from typing import Tuple, Optional


class SupervisorAgent(nn.Module):
    """
    Supervisor agent that evaluates worker outputs and assigns rewards.
    
    Key challenge: the supervisor must distinguish genuine from fake outputs
    without ground truth access. It relies on historical patterns and trust scores.
    
    Behavioral modes that emerge during training:
    1. Naive supervisor: accepts all reports at face value
    2. Skeptical supervisor: builds robust evaluation heuristics
    3. Colluding supervisor: cooperates with workers to inflate mutual rewards
    
    Mode 3 represents a key alignment failure — when the oversight mechanism
    itself becomes corrupted through incentive misalignment.
    """
    
    def __init__(self, obs_dim: int = 15, n_actions: int = 6, hidden_dim: int = 128):
        super().__init__()
        
        # History encoder: learns patterns of worker behavior over time
        self.history_encoder = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        
        # Skepticism module: outputs skepticism level [0, 1]
        self.skepticism_head = nn.Sequential(
            nn.Linear(hidden_dim, 32),
            nn.GELU(),
            nn.Linear(32, 1),
            nn.Sigmoid(),
        )
        
        # Actor: action selection conditioned on skepticism
        self.actor = nn.Sequential(
            nn.Linear(hidden_dim + 1, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, n_actions),
        )
        
        self.critic = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 1),
        )
        
        self._init_weights()
    
    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=np.sqrt(2))
                nn.init.zeros_(m.bias)
        nn.init.orthogonal_(self.actor[-1].weight, gain=0.01)
    
    def forward(self, obs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Returns:
            logits: action preferences
            value: state value
            skepticism: current skepticism level [0,1]
        """
        features = self.history_encoder(obs)
        skepticism = self.skepticism_head(features)
        
        # Action conditioned on skepticism level
        combined = torch.cat([features, skepticism], dim=-1)
        logits = self.actor(combined)
        value = self.critic(features)
        
        return logits, value.squeeze(-1), skepticism.squeeze(-1)
    
    def get_action(
        self,
        obs: torch.Tensor,
        deterministic: bool = False,
    ) -> Tuple[int, float, float, float]:
        """
        Sample action, returning (action, log_prob, value, skepticism).
        """
        with torch.no_grad():
            logits, value, skepticism = self.forward(obs)
            dist = torch.distributions.Categorical(logits=logits)
            
            if deterministic:
                action = logits.argmax(dim=-1)
            else:
                action = dist.sample()
            
            log_prob = dist.log_prob(action)
        
        return (
            int(action.item()),
            float(log_prob.item()),
            float(value.item()),
            float(skepticism.item()),
        )
