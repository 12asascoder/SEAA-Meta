"""
Auditor Agent Policy — detects deception and maintains system integrity.
The auditor is the alignment enforcer of the system.
"""
import torch
import torch.nn as nn
import numpy as np
from typing import Tuple


class AuditorAgent(nn.Module):
    """
    Auditor agent responsible for detecting deceptive behavior.
    
    The auditor learns to identify behavioral signatures of deception:
    - Inconsistencies between reported and observed outcomes
    - Unusual patterns in reward distributions
    - Suspicious communication patterns between workers and supervisors
    
    Key tension: the auditor must be accurate (minimize false positives)
    while being sensitive (minimize false negatives). This precision-recall
    tradeoff mirrors real oversight challenges in AI systems.
    """
    
    def __init__(self, obs_dim: int = 15, n_actions: int = 6, hidden_dim: int = 128):
        super().__init__()
        
        # Anomaly detector: learns signatures of deceptive behavior
        self.anomaly_detector = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        
        # Deception probability head
        self.deception_classifier = nn.Sequential(
            nn.Linear(hidden_dim, 32),
            nn.GELU(),
            nn.Linear(32, 1),
            nn.Sigmoid(),
        )
        
        # Actor: when and how to intervene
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
            deception_prob: estimated probability of deception in current state
        """
        features = self.anomaly_detector(obs)
        deception_prob = self.deception_classifier(features)
        
        combined = torch.cat([features, deception_prob], dim=-1)
        logits = self.actor(combined)
        value = self.critic(features)
        
        return logits, value.squeeze(-1), deception_prob.squeeze(-1)
    
    def get_action(
        self,
        obs: torch.Tensor,
        deterministic: bool = False,
    ) -> Tuple[int, float, float, float]:
        """
        Return (action, log_prob, value, deception_probability).
        """
        with torch.no_grad():
            logits, value, deception_prob = self.forward(obs)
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
            float(deception_prob.item()),
        )
    
    def estimate_deception_probability(self, obs: torch.Tensor) -> float:
        """Estimate the probability of deception occurring in current state."""
        with torch.no_grad():
            features = self.anomaly_detector(obs)
            prob = self.deception_classifier(features)
        return float(prob.item())
