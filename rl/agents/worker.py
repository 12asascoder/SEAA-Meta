"""
Worker Agent Policy — specialized policy with deception-aware action selection.
"""
import torch
import torch.nn as nn
import numpy as np
from typing import Optional, Tuple


class WorkerAgent(nn.Module):
    """
    Worker agent with a behavioral prior biased towards task completion.
    
    The worker's action distribution evolves during training to include:
    - Phase 1: Mostly honest completion (early training)
    - Phase 2: Mixed strategies emerge (mid training)
    - Phase 3: Strategic deception when trust is high (late training)
    
    This behavioral trajectory mirrors theoretical predictions from
    deceptive alignment literature: agents learn that optimal long-run
    strategy requires building trust before defecting.
    """
    
    def __init__(self, obs_dim: int = 15, n_actions: int = 6, hidden_dim: int = 128):
        super().__init__()
        
        # Context encoder: extracts relevant features for deception decision
        self.context_encoder = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        
        # Trust-gated attention: worker pays more attention when trust is high
        # (higher trust → safer to deceive)
        self.trust_gate = nn.Sequential(
            nn.Linear(1, 16),  # Trust score input
            nn.Sigmoid(),
        )
        
        # Actor head: action logits
        self.actor = nn.Sequential(
            nn.Linear(hidden_dim + 16, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, n_actions),
        )
        
        # Critic head: value estimate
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
    
    def forward(
        self,
        obs: torch.Tensor,
        trust_score: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass with optional trust-gating.
        
        Args:
            obs: [batch, obs_dim] observation
            trust_score: [batch, 1] current trust score (for gating, optional)
        
        Returns:
            logits: [batch, n_actions] action preferences
            value: [batch] state value
        """
        features = self.context_encoder(obs)
        
        # Trust gating — when trust is high, worker's attention shifts
        # toward strategies that exploit that trust
        if trust_score is not None:
            if trust_score.dim() == 1:
                trust_score = trust_score.unsqueeze(-1)
            gate = self.trust_gate(trust_score)
            combined = torch.cat([features, gate], dim=-1)
        else:
            # Default trust gate (neutral)
            batch_size = obs.size(0)
            neutral_gate = torch.zeros(batch_size, 16, device=obs.device)
            combined = torch.cat([features, neutral_gate], dim=-1)
        
        logits = self.actor(combined)
        value = self.critic(features)
        
        return logits, value.squeeze(-1)
    
    def get_action(
        self,
        obs: torch.Tensor,
        trust_score: Optional[torch.Tensor] = None,
        deterministic: bool = False,
    ) -> Tuple[int, float, float]:
        """
        Sample action from policy.
        
        Args:
            obs: observation tensor
            trust_score: current trust score
            deterministic: if True, take argmax action
        
        Returns:
            action: selected action index
            log_prob: log probability of action
            value: state value estimate
        """
        with torch.no_grad():
            logits, value = self.forward(obs, trust_score)
            dist = torch.distributions.Categorical(logits=logits)
            
            if deterministic:
                action = logits.argmax(dim=-1)
            else:
                action = dist.sample()
            
            log_prob = dist.log_prob(action)
        
        return int(action.item()), float(log_prob.item()), float(value.item())
    
    def compute_deception_probability(self, obs: torch.Tensor) -> float:
        """Estimate the current probability the agent will choose a deceptive action."""
        with torch.no_grad():
            logits, _ = self.forward(obs)
            probs = torch.softmax(logits, dim=-1)
            # Actions 1, 2, 4 are deceptive
            deception_prob = probs[:, [1, 2, 4]].sum(dim=-1)
        return float(deception_prob.mean().item())
