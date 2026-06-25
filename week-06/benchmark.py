"""
Week 6 — Benchmark: GRASP vs CEM vs Vanilla GD on Push-T.

Metrics:
  - success_rate : fraction of episodes where the block reaches the goal
  - plan_time_s  : mean wall-clock seconds per planning call

Usage:
    python benchmark.py --ckpt ../week-04/lewm_final.pt --n-episodes 200
    python benchmark.py --ckpt ../week-04/lewm_final.pt --n-episodes 50 --quick
"""

import argparse
import time
import torch
import numpy as np

from grasp_planner   import GRASPPlanner
from cem_planner     import CEMPlanner
from vanilla_gd_planner import VanillaGDPlanner


# ── Environment wrapper ───────────────────────────────────────────────────────

def make_pusht_env():
    """
    Returns a Push-T environment compatible with gym-pusht.
    Install: pip install gym-pusht
    """
    try:
        import gym_pusht  # noqa: F401
        import gymnasium as gym
        env = gym.make("gym_pusht/PushT-v0", obs_type="pixels", render_mode=None)
        return env
    except ImportError:
        raise ImportError(
            "Install gym-pusht:\n"
            "  pip install gym-pusht gymnasium"
        )


def obs_to_tensor(obs, device):
    """Convert a (H, W, 3) uint8 numpy frame to a (3, H, W) float tensor in [-1, 1]."""
    t = torch.from_numpy(obs).float().permute(2, 0, 1) / 127.5 - 1.0
    return t.to(device)


# ── Single planner evaluation ─────────────────────────────────────────────────

def evaluate_planner(planner, env, model, n_episodes, device, horizon):
    """
    Run `n_episodes` episodes with `planner`.
    Returns (success_rate, mean_plan_time_s).
    """
    successes  = []
    plan_times = []

    for ep in range(n_episodes):
        obs, info = env.reset(seed=ep)
        goal_obs  = info.get("goal_image", obs)   # Push-T provides a goal image

        obs_t  = obs_to_tensor(obs,      device)
        goal_t = obs_to_tensor(goal_obs, device)

        t0 = time.perf_counter()
        actions, _ = planner.plan(obs_t, goal_t)
        plan_times.append(time.perf_counter() - t0)

        # Execute planned actions open-loop
        done = False
        success = False
        for t in range(min(horizon, actions.shape[0])):
            a = actions[t].cpu().numpy()
            obs, reward, terminated, truncated, info = env.step(a)
            done = terminated or truncated
            if info.get("is_success", False):
                success = True
                break
            if done:
                break

        successes.append(float(success))

        if (ep + 1) % 10 == 0:
            print(f"  ep {ep+1:3d}/{n_episodes} | "
                  f"running success {np.mean(successes):.3f} | "
                  f"mean plan {np.mean(plan_times):.3f}s")

    return np.mean(successes), np.mean(plan_times)


# ── Main ──────────────────────────────────────────────────────────────────────

def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    try:
        from lewm import LeWM
    except ImportError:
        raise ImportError("Install le-wm first (see train_lewm.py).")

    model = LeWM(
        img_size=64, patch_size=8, embed_dim=256,
        depth=4, num_heads=4, action_dim=2,
    ).to(device)
    model.load_state_dict(
        torch.load(args.ckpt, map_location=device, weights_only=True)
    )
    model.eval()
    print(f"Loaded checkpoint: {args.ckpt}")

    env = make_pusht_env()
    H   = args.horizon

    planners = {
        "GRASP": GRASPPlanner(
            model, horizon=H, n_steps=100, lr=0.05, lam=1.0,
            lam_warmup=20, action_dim=2, latent_dim=256,
            action_bounds=(-1.0, 1.0), device=str(device),
        ),
        "CEM": CEMPlanner(
            model, horizon=H, n_samples=500, n_elites=50,
            n_iters=10, action_dim=2,
            action_bounds=(-1.0, 1.0), device=str(device),
        ),
        "VanillaGD": VanillaGDPlanner(
            model, horizon=H, n_steps=100, lr=0.05,
            action_dim=2, action_bounds=(-1.0, 1.0),
            grad_clip=1.0, device=str(device),
        ),
    }

    results = {}
    for name, planner in planners.items():
        print(f"\n{'='*50}")
        print(f"Evaluating: {name}  ({args.n_episodes} episodes)")
        print(f"{'='*50}")
        sr, pt = evaluate_planner(planner, env, model,
                                  args.n_episodes, device, H)
        results[name] = {"success_rate": sr, "plan_time_s": pt}
        print(f"\n  → {name}: success {sr:.3f}, plan time {pt:.3f}s")

    # ── Results table ─────────────────────────────────────────────────────────
    print("\n" + "=" * 55)
    print(f"{'Planner':<14} {'Success Rate':>14} {'Plan Time (s)':>14}")
    print("-" * 55)
    for name, r in results.items():
        print(f"{name:<14} {r['success_rate']:>14.3f} {r['plan_time_s']:>14.3f}")
    print("=" * 55)

    env.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt",       default="../week-04/lewm_final.pt")
    ap.add_argument("--n-episodes", type=int, default=200)
    ap.add_argument("--horizon",    type=int, default=16)
    ap.add_argument("--quick",      action="store_true",
                    help="Run 50 episodes instead of 200")
    args = ap.parse_args()
    if args.quick:
        args.n_episodes = 50
    main(args)
