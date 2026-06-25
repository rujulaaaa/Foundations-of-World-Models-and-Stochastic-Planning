"""
Week 6 — CEM (Cross-Entropy Method) baseline planner.

CEM is the standard sampling-based planner used in model-based RL.
At each iteration it:
  1. Samples N action sequences from a Gaussian.
  2. Rolls them out through the dynamics model.
  3. Keeps the top-k sequences by cost (elite set).
  4. Refits the Gaussian mean and std to the elite set.

No gradients are used. This makes it robust to Jacobian instability
but expensive in high action dimensions and at long horizons.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class CEMPlanner:
    """
    CEM planner that rolls out a trained dynamics model.

    Parameters
    ----------
    model : nn.Module
        Trained LeWM model exposing encode() and predict().
    horizon : int
        Planning horizon T.
    n_samples : int
        Number of candidate trajectories per CEM iteration.
    n_elites : int
        Number of top trajectories used to refit the Gaussian.
    n_iters : int
        Number of CEM iterations.
    action_dim : int
    action_bounds : tuple[float, float]
    device : str | torch.device
    """

    def __init__(
        self,
        model: nn.Module,
        horizon: int = 16,
        n_samples: int = 500,
        n_elites: int = 50,
        n_iters: int = 10,
        action_dim: int = 2,
        action_bounds: tuple = (-1.0, 1.0),
        device: str = "cpu",
    ):
        self.model = model.eval()
        self.T = horizon
        self.N = n_samples
        self.K = n_elites
        self.n_iters = n_iters
        self.action_dim = action_dim
        self.action_lo, self.action_hi = action_bounds
        self.device = torch.device(device)

    @torch.no_grad()
    def _encode(self, obs: torch.Tensor) -> torch.Tensor:
        return self.model.encode(obs.to(self.device))

    @torch.no_grad()
    def _rollout_cost(
        self,
        z0: torch.Tensor,       # (1, D)
        z_goal: torch.Tensor,   # (1, D)
        action_seqs: torch.Tensor,  # (N, T, A)
    ) -> torch.Tensor:
        """Roll out N action sequences and return their goal costs. Shape: (N,)."""
        N, T, A = action_seqs.shape
        z = z0.expand(N, -1)   # (N, D)
        for t in range(T):
            z = self.model.predict(z, action_seqs[:, t, :])
        return F.mse_loss(z, z_goal.expand(N, -1), reduction="none").sum(dim=-1)

    @torch.no_grad()
    def plan(
        self,
        obs: torch.Tensor,
        goal_obs: torch.Tensor,
    ) -> tuple:
        z0     = self._encode(obs.unsqueeze(0))
        z_goal = self._encode(goal_obs.unsqueeze(0))

        # Initialise Gaussian over action sequences
        mu  = torch.zeros(self.T, self.action_dim, device=self.device)
        std = torch.ones(self.T, self.action_dim,  device=self.device)

        for _ in range(self.n_iters):
            # Sample N trajectories
            eps  = torch.randn(self.N, self.T, self.action_dim, device=self.device)
            seqs = (mu.unsqueeze(0) + std.unsqueeze(0) * eps).clamp(
                self.action_lo, self.action_hi
            )

            # Score and keep top-K
            costs = self._rollout_cost(z0, z_goal, seqs)
            elite_idx = costs.argsort()[:self.K]
            elites    = seqs[elite_idx]

            # Refit Gaussian
            mu  = elites.mean(dim=0)
            std = elites.std(dim=0).clamp(min=1e-3)

        info = {"final_mu_norm": mu.norm().item(), "final_std_mean": std.mean().item()}
        return mu.detach(), info
