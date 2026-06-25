"""
Week 6 — GRASPPlanner implementation on top of a trained LeWM model.

GRASP: Gradient-based Stochastic Planner.
Key design choices vs vanilla gradient planning:
  - Lifted variables: actions AND virtual latent states are jointly optimised.
  - Stop-gradient on state inputs: only action Jacobians propagate per step.
  - Lambda warmup: dynamics penalty tightens gradually so goal cost steers first.
  - Langevin noise: injected after each Adam step for exploration.
  - Action clipping: keeps actions inside the environment's valid range.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class GRASPPlanner:
    """
    Plan a sequence of actions using GRASP.

    Parameters
    ----------
    model : nn.Module
        Trained LeWM model. Must expose:
            model.encode(obs)         -> z  (B, D)
            model.predict(z, action)  -> z' (B, D)
        Called in eval mode; model weights are never modified.
    horizon : int
        Number of action steps T to plan.
    n_steps : int
        Number of Langevin / Adam optimisation steps.
    lr : float
        Learning rate for the inner Adam optimiser.
    lam : float
        Final dynamics penalty weight λ.
    lam_warmup : int
        Number of steps over which λ is linearly warmed up from 0.
    action_dim : int
        Dimensionality of each action vector.
    latent_dim : int
        Dimensionality of the latent space.
    action_bounds : tuple[float, float]
        (low, high) clamp range applied after every noise injection.
    noise_scale_factor : float
        Langevin noise is sqrt(2 * lr * noise_scale_factor). Set < 1 to
        reduce exploration, > 1 to increase it.
    device : str | torch.device
    """

    def __init__(
        self,
        model: nn.Module,
        horizon: int = 16,
        n_steps: int = 100,
        lr: float = 0.05,
        lam: float = 1.0,
        lam_warmup: int = 20,
        action_dim: int = 2,
        latent_dim: int = 256,
        action_bounds: tuple = (-1.0, 1.0),
        noise_scale_factor: float = 1.0,
        device: str = "cpu",
    ):
        self.model = model.eval()
        self.T = horizon
        self.n_steps = n_steps
        self.lr = lr
        self.lam = lam
        self.lam_warmup = lam_warmup
        self.action_dim = action_dim
        self.latent_dim = latent_dim
        self.action_lo, self.action_hi = action_bounds
        self.noise_scale = noise_scale_factor
        self.device = torch.device(device)

    @torch.no_grad()
    def _encode(self, obs: torch.Tensor) -> torch.Tensor:
        return self.model.encode(obs.to(self.device))

    def plan(
        self,
        obs: torch.Tensor,
        goal_obs: torch.Tensor,
    ) -> torch.Tensor:
        """
        Plan from `obs` toward `goal_obs`.

        Returns
        -------
        actions : torch.Tensor  shape (T, action_dim)
            Optimised action sequence.
        info : dict
            Diagnostic scalars from the final optimisation step.
        """
        z0     = self._encode(obs.unsqueeze(0))      # (1, D) — stop-gradiented below
        z_goal = self._encode(goal_obs.unsqueeze(0)) # (1, D)

        # Plan variables: actions and virtual latent states
        actions = nn.Parameter(
            torch.zeros(self.T, self.action_dim, device=self.device)
        )
        states = nn.Parameter(
            torch.randn(self.T, self.latent_dim, device=self.device) * 0.1
        )

        optimiser = torch.optim.Adam([actions, states], lr=self.lr)

        for step in range(self.n_steps):
            # Linear lambda warmup
            lam = self.lam * min(1.0, (step + 1) / max(1, self.lam_warmup))

            # ── Dynamics penalty (stop-gradient on state inputs) ──────────────
            L_dyn  = torch.tensor(0.0, device=self.device)
            z_prev = z0.detach()             # sg(z_0)
            for t in range(self.T):
                # Only the action Jacobian ∂f/∂a_t appears here;
                # ∂f/∂z_t is blocked by .detach() → no Jacobian chain.
                z_pred  = self.model.predict(z_prev.detach(), actions[t].unsqueeze(0))
                L_dyn  += F.mse_loss(states[t].unsqueeze(0), z_pred)
                z_prev  = states[t].unsqueeze(0)

            # ── Goal cost ──────────────────────────────────────────────────────
            L_goal = F.mse_loss(states[-1].unsqueeze(0), z_goal.detach())

            loss = L_goal + lam * L_dyn
            optimiser.zero_grad(set_to_none=True)
            loss.backward()
            optimiser.step()

            # ── Langevin noise injection ───────────────────────────────────────
            noise_std = (2 * self.lr * self.noise_scale) ** 0.5
            with torch.no_grad():
                actions.data += noise_std * torch.randn_like(actions)
                states.data  += noise_std * torch.randn_like(states)
                # Keep actions inside the valid range
                actions.data.clamp_(self.action_lo, self.action_hi)

        info = {
            "L_goal": L_goal.item(),
            "L_dyn":  L_dyn.item(),
            "lam":    lam,
        }
        return actions.detach(), info

    def plan_receding_horizon(
        self,
        obs: torch.Tensor,
        goal_obs: torch.Tensor,
        n_execute: int = 1,
    ) -> torch.Tensor:
        """
        Model-predictive control: plan, execute `n_execute` actions,
        re-encode the new observation, replan.

        Returns the first n_execute actions from each replanning step.
        The caller is responsible for stepping the environment.
        """
        actions, _ = self.plan(obs, goal_obs)
        return actions[:n_execute]
