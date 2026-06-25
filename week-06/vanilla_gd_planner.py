"""
Week 6 — Vanilla gradient descent planner (baseline).

Minimises cost(z_T) by backpropagating through the full unrolled dynamics:
    z_1 = f(z_0, a_0),  z_2 = f(z_1, a_1),  ...,  z_T = f(z_{T-1}, a_{T-1})

No lifting, no stop-gradient.  At T > ~10 the Jacobian chain makes gradients
numerically unstable — this is exactly the failure mode GRASP is designed to fix.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class VanillaGDPlanner:
    """
    Vanilla gradient planning through unrolled dynamics.

    Included as a baseline to confirm that gradient instability is real at
    longer horizons and that GRASP's improvements are not trivial.

    Parameters
    ----------
    model : nn.Module
        Trained LeWM model exposing encode() and predict().
    horizon : int
    n_steps : int
        Number of gradient steps.
    lr : float
    action_dim : int
    action_bounds : tuple[float, float]
    grad_clip : float
        Gradient clipping threshold — mitigates (but does not fix) explosion.
    device : str | torch.device
    """

    def __init__(
        self,
        model: nn.Module,
        horizon: int = 16,
        n_steps: int = 100,
        lr: float = 0.05,
        action_dim: int = 2,
        action_bounds: tuple = (-1.0, 1.0),
        grad_clip: float = 1.0,
        device: str = "cpu",
    ):
        self.model = model.eval()
        self.T = horizon
        self.n_steps = n_steps
        self.lr = lr
        self.action_dim = action_dim
        self.action_lo, self.action_hi = action_bounds
        self.grad_clip = grad_clip
        self.device = torch.device(device)

    @torch.no_grad()
    def _encode(self, obs: torch.Tensor) -> torch.Tensor:
        return self.model.encode(obs.to(self.device))

    def plan(
        self,
        obs: torch.Tensor,
        goal_obs: torch.Tensor,
    ) -> tuple:
        z0     = self._encode(obs.unsqueeze(0))
        z_goal = self._encode(goal_obs.unsqueeze(0))

        actions = nn.Parameter(
            torch.zeros(self.T, self.action_dim, device=self.device)
        )
        optimiser = torch.optim.Adam([actions], lr=self.lr)

        for _ in range(self.n_steps):
            # Unroll dynamics — NO stop-gradient, NO lifted states.
            # Full Jacobian chain: ∂z_T/∂a_0 = ∏_{t=0}^{T-1} ∂f/∂z_t · ∂f/∂a_0
            z = z0.detach()
            for t in range(self.T):
                z = self.model.predict(z, actions[t].unsqueeze(0))

            loss = F.mse_loss(z, z_goal.detach())
            optimiser.zero_grad(set_to_none=True)
            loss.backward()

            # Gradient clipping — does not fix instability, just caps it
            torch.nn.utils.clip_grad_norm_([actions], self.grad_clip)
            optimiser.step()

            with torch.no_grad():
                actions.data.clamp_(self.action_lo, self.action_hi)

        info = {"final_loss": loss.item()}
        return actions.detach(), info
