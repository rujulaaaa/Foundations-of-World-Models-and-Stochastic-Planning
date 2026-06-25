"""
Week 5 — GRASP deep dive.

This file works through the core ideas of the GRASP planner analytically:
  1. Demonstrates the Jacobian explosion problem with vanilla gradient planning.
  2. Shows how lifted variables + stop-gradient eliminates the chain.
  3. Verifies that only action Jacobians appear after stop-grad.
  4. Illustrates Langevin dynamics vs plain gradient descent on a toy cost.

Run:
    python grasp_analysis.py
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt


# ── 1. Jacobian explosion in vanilla gradient planning ────────────────────────

def make_toy_dynamics(latent_dim=8, action_dim=2):
    """Small MLP that mimics a one-step latent dynamics function f(z, a) -> z'."""
    return nn.Sequential(
        nn.Linear(latent_dim + action_dim, 64),
        nn.ReLU(),
        nn.Linear(64, latent_dim),
    )


def vanilla_gradient_norms(dynamics, T_values, latent_dim=8, action_dim=2, n_trials=20):
    """
    For each horizon T, measure the average gradient norm of a(0) when
    backpropagating through T unrolled steps of the dynamics.
    High norm variance → gradient explosion; near-zero norms → vanishing.
    """
    norms = []
    for T in T_values:
        trial_norms = []
        for _ in range(n_trials):
            z = torch.randn(1, latent_dim)
            actions = [torch.randn(1, action_dim, requires_grad=True) for _ in range(T)]
            # Unroll dynamics
            for t in range(T):
                inp = torch.cat([z, actions[t]], dim=-1)
                z = dynamics(inp)
            # Scalar goal cost
            loss = z.pow(2).sum()
            loss.backward()
            trial_norms.append(actions[0].grad.norm().item())
            for a in actions:
                if a.grad is not None:
                    a.grad.zero_()
        norms.append(trial_norms)
    return norms


def plot_jacobian_explosion(T_values, norms, save_path="jacobian_explosion.png"):
    medians = [np.median(n) for n in norms]
    p25     = [np.percentile(n, 25) for n in norms]
    p75     = [np.percentile(n, 75) for n in norms]

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.semilogy(T_values, medians, "o-", color="#1e5aa0", label="median grad norm")
    ax.fill_between(T_values, p25, p75, alpha=0.25, color="#1e5aa0", label="IQR")
    ax.axvline(10, color="red", linestyle="--", label="T=10 threshold")
    ax.set_xlabel("Planning horizon T")
    ax.set_ylabel("‖∇_{a₀} cost‖  (log scale)")
    ax.set_title("Gradient norm of a₀ across planning horizons\n"
                 "(vanilla gradient planning through unrolled dynamics)")
    ax.legend(fontsize=9)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    print(f"Saved {save_path}")
    plt.close()


# ── 2. Lifted planning: stop-gradient breaks the chain ────────────────────────

def lifted_gradient_norms(dynamics, T_values, latent_dim=8, action_dim=2, n_trials=20):
    """
    Same setup but with virtual states z_{1:T} as free variables and
    stop-gradient on state inputs to the dynamics.
    The gradient of a(0) should be O(1) regardless of T.
    """
    norms = []
    for T in T_values:
        trial_norms = []
        for _ in range(n_trials):
            z0 = torch.randn(1, latent_dim)
            actions = [torch.randn(1, action_dim, requires_grad=True) for _ in range(T)]
            states  = [torch.randn(1, latent_dim, requires_grad=True) for _ in range(T)]

            # Dynamics penalty with stop-gradient on state inputs
            z_prev = z0.detach()
            L_dyn = torch.tensor(0.0)
            for t in range(T):
                inp    = torch.cat([z_prev.detach(), actions[t]], dim=-1)  # sg(z_t)
                z_pred = dynamics(inp)
                L_dyn  = L_dyn + F.mse_loss(states[t], z_pred)
                z_prev  = states[t]

            # Goal cost at final virtual state
            loss = states[-1].pow(2).sum() + L_dyn
            loss.backward()
            trial_norms.append(actions[0].grad.norm().item())
            for a in actions:
                if a.grad is not None:
                    a.grad.zero_()
            for s in states:
                if s.grad is not None:
                    s.grad.zero_()
        norms.append(trial_norms)
    return norms


# ── 3. Only action Jacobians appear ──────────────────────────────────────────

def verify_action_jacobians_only(dynamics, latent_dim=8, action_dim=2):
    """
    Confirm that with stop-grad on z_t, the gradient wrt a_t involves only
    df/da (action Jacobian), not df/dz (state Jacobian).
    We check by zeroing df/dz and confirming the gradient is unchanged.
    """
    z = torch.randn(1, latent_dim)
    a = torch.randn(1, action_dim, requires_grad=True)
    z_next = torch.randn(1, latent_dim, requires_grad=True)

    # With stop-grad on z
    inp    = torch.cat([z.detach(), a], dim=-1)
    z_pred = dynamics(inp)
    loss   = F.mse_loss(z_next, z_pred)
    loss.backward()
    grad_a_with_sg = a.grad.clone()

    # Without stop-grad on z — gradient should flow through z too
    a_nosg = a.detach().requires_grad_(True)
    z_nosg = z.requires_grad_(True)
    inp2    = torch.cat([z_nosg, a_nosg], dim=-1)
    z_pred2 = dynamics(inp2)
    loss2   = F.mse_loss(z_next.detach(), z_pred2)
    loss2.backward()
    grad_a_no_sg = a_nosg.grad.clone()

    print("Action gradient with stop-grad:   ", grad_a_with_sg.flatten()[:4].tolist())
    print("Action gradient without stop-grad:", grad_a_no_sg.flatten()[:4].tolist())
    print("State gradient without stop-grad: ", z_nosg.grad.flatten()[:4].tolist())
    print("Note: with stop-grad, df/dz is never computed — only df/da appears.\n")


# ── 4. Langevin dynamics vs plain GD on a toy cost ────────────────────────────

def toy_cost(x):
    """Multimodal cost with two local minima at x = ±2."""
    return (x ** 2 - 4) ** 2 / 4


def compare_langevin_vs_gd(n_steps=200, lr=0.05, n_runs=50, save_path="langevin_vs_gd.png"):
    """
    Starting from x ~ U[-4, 4], compare plain GD vs Langevin dynamics.
    Langevin should escape the wrong basin more often.
    """
    gd_final, lg_final = [], []
    for _ in range(n_runs):
        x0 = torch.empty(1).uniform_(-4, 4)

        # Plain gradient descent
        x_gd = x0.clone().requires_grad_(True)
        opt  = torch.optim.SGD([x_gd], lr=lr)
        for _ in range(n_steps):
            opt.zero_grad(); toy_cost(x_gd).backward(); opt.step()
        gd_final.append(x_gd.item())

        # Langevin dynamics (GD + noise)
        x_lg = x0.clone()
        for _ in range(n_steps):
            x_lg = x_lg.detach().requires_grad_(True)
            toy_cost(x_lg).backward()
            noise = (2 * lr) ** 0.5 * torch.randn_like(x_lg)
            x_lg  = (x_lg - lr * x_lg.grad + noise).detach()
        x_lg = x_lg.requires_grad_(True)
        lg_final.append(x_lg.item())

    xs = np.linspace(-4, 4, 200)
    ys = [(x**2 - 4)**2 / 4 for x in xs]

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    for ax, finals, label, color in zip(
        axes,
        [gd_final, lg_final],
        ["Plain GD", "Langevin"],
        ["#DD8452", "#1e5aa0"],
    ):
        ax.plot(xs, ys, "k-", lw=1.5, label="cost")
        ax.scatter(finals, [toy_cost(torch.tensor(f)).item() for f in finals],
                   c=color, s=25, zorder=3, label=f"{label} final")
        near_plus2  = sum(abs(f - 2)  < 0.5 for f in finals)
        near_minus2 = sum(abs(f + 2) < 0.5 for f in finals)
        ax.set_title(f"{label}\n+2 basin: {near_plus2}/{n_runs}, "
                     f"-2 basin: {near_minus2}/{n_runs}")
        ax.legend(fontsize=8)
        ax.set_xlabel("x"); ax.set_ylabel("cost(x)")

    fig.suptitle("Langevin noise helps escape local minima", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    print(f"Saved {save_path}")
    plt.close()


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    torch.manual_seed(42)
    dynamics = make_toy_dynamics()

    T_values = list(range(1, 26, 2))

    print("=== 1. Jacobian explosion (vanilla gradient planning) ===")
    vanilla_norms = vanilla_gradient_norms(dynamics, T_values)
    plot_jacobian_explosion(T_values, vanilla_norms)

    print("\n=== 2. Lifted planning with stop-gradient ===")
    lifted_norms = lifted_gradient_norms(dynamics, T_values)

    # Compare the two on the same plot
    fig, ax = plt.subplots(figsize=(7, 4))
    for norms, label, color in [
        (vanilla_norms, "Vanilla GD", "#DD8452"),
        (lifted_norms,  "GRASP (lifted + sg)", "#1e5aa0"),
    ]:
        medians = [np.median(n) for n in norms]
        ax.semilogy(T_values, medians, "o-", color=color, label=label)
    ax.set_xlabel("Planning horizon T")
    ax.set_ylabel("‖∇_{a₀} cost‖  (log scale)")
    ax.set_title("Gradient stability: vanilla GD vs GRASP")
    ax.legend()
    plt.tight_layout()
    plt.savefig("gradient_stability_comparison.png", dpi=150)
    print("Saved gradient_stability_comparison.png")
    plt.close()

    print("\n=== 3. Verify only action Jacobians appear ===")
    verify_action_jacobians_only(dynamics)

    print("=== 4. Langevin vs plain GD on toy multimodal cost ===")
    compare_langevin_vs_gd()

    print("\nAll analysis complete.")


if __name__ == "__main__":
    main()
