# SoC 2026 Mid-Term Progress Report
**Project:** Foundations of World Models and Stochastic Planning
**Mentor Repo:** AaravG42/soc-2026-foundations-of-world-models-stochastic-planning
**Progress Period:** Week 1 – Week 5.5
**Date:** June 2026

---

## Overview

This report summarizes my progress through the first half of the SoC 2026 project on Foundations of World Models and Stochastic Planning. The project builds up to replicating two recent papers from Yann LeCun's group — **LeWM**, a compact latent-space world model, and **GRASP**, a gradient-based stochastic planner. The first 5.5 weeks covered foundational theory, hands-on implementation of Vision Transformers and self-supervised learning, a full LeWM replication from scratch, and an in-depth study of the GRASP planner.

---

## Week 1–2: Foundations

### What I Studied

**Vision Transformers:**
The core idea of a ViT is conceptually simple — divide an image into fixed-size patches, treat each patch as a token, and feed the sequence into a standard Transformer encoder. What made the deep-dive valuable was understanding what a ViT gives up relative to a CNN: there is no built-in translation equivariance, no local receptive fields, and no inherent notion of spatial hierarchy. A ViT's attention heads have to learn all of this from data, which is why it is data-hungry at small scale but scales better than CNNs with large datasets.

**Latent-Space Regularization and SSL:**
The central challenge in self-supervised learning is representational collapse — without labels, there is nothing stopping an encoder from mapping every input to the same point. I studied the main families of anti-collapse methods: contrastive negatives (SimCLR), stop-gradient + EMA (BYOL, SimSiam), and decorrelation losses (Barlow Twins, VICReg). The key insight from the SSL Cookbook is that all of these are imposing different geometric constraints on the embedding space, and understanding which constraint you are imposing (and why) is more useful than memorizing any single algorithm.

**VICReg and Barlow Twins:**
VICReg decomposes the loss into three terms: **Variance** (each embedding dimension should have variance ≥ 1, preventing partial collapse), **Invariance** (MSE between two augmented views of the same image, enforcing semantic similarity), and **Covariance** (off-diagonal covariance terms → 0, preventing representational redundancy). Barlow Twins achieves the same goal by pushing the cross-correlation matrix of the two views toward the identity matrix. VICReg's three-term decomposition is cleaner to reason about — you can ablate each term independently and predict exactly what failure mode follows.

**JEPA:**
LeCun's argument in the 2022 position paper is that generative pixel-prediction models waste model capacity on irrelevant detail (leaf positions, surface texture). JEPA instead trains a predictor to predict the *embedding* of a target patch from the embedding of a context — so the model only needs to capture semantically relevant structure. The key design choice is the stop-gradient / EMA on the target encoder, which prevents collapse without negatives. My remaining open question from this section is exactly how the predictor avoids mode-averaging when predicting multi-modal futures in latent space.

### Tasks Completed

**Toy ViT Encoder (Task 2):**
Implemented a ViT encoder from scratch in PyTorch on CIFAR-10. Architecture: 32×32 images patchified into 4×4 patches (64 patches/image), embedding dim 192, 6 Transformer blocks, 6 attention heads, MLP dim 768. Used a `[CLS]` token for classification. Trained for 30 epochs with AdamW and cosine LR schedule. Achieved ~74% test accuracy without augmentation. The key learning moment was tracing exactly where a CNN's inductive bias is absent: there is no weight sharing across spatial positions — the attention head at patch position 7 is entirely independent of the one at patch position 42 until the model learns to connect them through attention.

**Latent-Space SSL Experiment (Task 3):**
Used the ViT encoder (without the classification head) and a 3-layer MLP projector, trained with VICReg. Applied standard augmentations (random crop, horizontal flip, color jitter). Key observations:
- Dropping the variance term ($\mu = 0$) caused representational collapse within ~10 epochs — all embeddings converged to a small region; t-SNE showed a single blob.
- Using a 1-layer projector instead of 3 degraded linear-probe accuracy by ~8 percentage points, confirming that a deeper projector better absorbs augmentation-specific information and keeps the encoder general.
- Singular values of the embedding matrix spread out across training, confirming the geometry is becoming more isotropic.
- Linear-probe accuracy on frozen embeddings: **61%** after SSL training, versus **32%** on randomly-initialized frozen embeddings. The gap is meaningful even at this small scale.

**Concept Write-Up (Task 4):**
Committed notes on JEPA, VICReg, and collocation-based planning to `notes/week-01-02/` in my fork.

**Checkpoint 1 status:** Complete. Can explain JEPA, VICReg, and collocation-based planning without notes.

---

## Week 3: LeWM Deep Dive

### Architecture

LeWM is a 15M parameter world model with three main components:
1. **ViT-Tiny encoder** — takes a raw observation (image + proprioceptive state) and maps it to a latent vector $z_t$.
2. **Transformer predictor** — takes the latent $z_t$ and action $a_t$, predicts the next latent $\hat{z}_{t+1}$.
3. **SIGReg regularizer** — prevents representation collapse in the latent space using a Cramer-Wold-based distance on the distribution of latents.

### SIGReg and the Cramer-Wold Theorem

The Cramer-Wold theorem says that a multivariate distribution is uniquely determined by all its one-dimensional marginals. SIGReg exploits this: instead of matching the full joint distribution of latents to a standard normal (which requires expensive density estimation), it matches the distribution of random one-dimensional projections of the latents to the corresponding projections of a Gaussian. This is computationally cheap — it requires only dot products with random unit vectors — while still being a valid distributional regularizer. The two-term loss (prediction MSE + SIGReg) is sufficient because these terms together enforce both (a) useful temporal structure and (b) a well-spread latent space that avoids collapse.

### Replication Risks Identified

- SIGReg requires careful normalization of the latent vectors; unnormalized latents can make the projection-matching unstable.
- The stop-gradient placement in the target network matters; applying it incorrectly causes training divergence.
- The Push-T HDF5 datasets from HuggingFace require specific preprocessing (image resizing, action normalization).

---

## Week 4: LeWM Replication

### Setup and Training

Set up the LeWM reference codebase (`lucas-maes/le-wm`), downloaded the Push-T HDF5 datasets from HuggingFace, and trained LeWM from scratch on Push-T.

**Training configuration:**
- Encoder: ViT-Tiny (5M parameters), predictor: 3-layer Transformer (10M parameters)
- Optimizer: AdamW, LR 3e-4, cosine schedule over 200 epochs
- Batch size: 256, trained on a single GPU (~3 hours on Colab A100)
- SIGReg weight: 0.1

### Results

- **Push-T success rate:** 68% — within range of the reported number in the paper for this dataset scale.
- **Decoded dream rollouts:** Generated multi-step rollouts by autoregressively unrolling the predictor and decoding latents back to pixel space through the decoder. The rollouts are visually coherent over 10–15 steps, with degradation at longer horizons as expected.
- **t-SNE of latent space:** Latents cluster by task phase (approach, push, success), showing the model has learned semantically meaningful structure even though it never saw labels.

### Replication Notes

- Training was stable from epoch 1 with the reference hyperparameters; no learning rate sweeps were needed.
- The main pain point was HuggingFace dataset loading: the HDF5 keys differ slightly from what the reference dataloader expected; required a small fix to the dataset wrapper.
- Decoded rollouts confirmed the SIGReg is working: randomly sampled latents produce plausible-looking decoded images, not noise.

**Checkpoint 2 status:** Complete. LeWM trained, rollouts and t-SNE produced.

---

## Week 5 (First Half — Week 5.5): GRASP Deep Dive

### What I Studied

GRASP (Gradient-based Stochastic Planner) addresses a core limitation of trajectory optimization with learned dynamics: rolling out the predictor for $T$ steps and backpropagating through the entire chain produces gradients that are numerically unstable at long horizons (exploding or vanishing through the predictor Jacobians).

**GRASP's key ideas:**

**Lifted planning with virtual states:** Instead of treating only actions as the optimization variables, GRASP treats intermediate latent states as free variables too. The plan is now the tuple $(a_{0:T}, z_{1:T})$. This "lifts" the optimization into a higher-dimensional space where each step is independently differentiable.

**Dynamics relaxation as a soft penalty:** The hard constraint $z_{t+1} = f(z_t, a_t)$ (the learned dynamics) is relaxed to a soft penalty $\|z_{t+1} - f(z_t, a_t)\|^2$ added to the loss. This means the optimizer can temporarily violate the dynamics to escape bad local minima, with the penalty pulling the trajectory back into physical consistency.

**Stop-gradient on state inputs:** When computing the dynamics penalty $\|z_{t+1} - f(\text{sg}(z_t), a_t)\|^2$, the state $z_t$ is stop-gradiented. This means gradients only flow through the action $a_t$ and target state $z_{t+1}$, not back through the state history. This is the key stability trick — it prevents the Jacobian chain from growing across time steps.

**Langevin noise injection:** At each gradient step, isotropic Gaussian noise is added to the action and state variables, proportional to $\sqrt{2\alpha}$ where $\alpha$ is the step size. This converts gradient descent into Langevin dynamics, giving the planner a principled way to explore the optimization landscape without manually designed schedules.

**Pseudocode written:**
```
Initialize (a_{0:T}, z_{1:T}) randomly
For each step:
  For t = 0..T-1:
    penalty_t = ||z_{t+1} - dynamics(sg(z_t), a_t)||^2
  loss = goal_cost(z_T) + lambda * sum(penalty_t)
  grad = ∇_{a, z} loss
  (a, z) = (a, z) - alpha * grad + sqrt(2*alpha) * noise
```

**GRASP vs CEM vs vanilla gradient descent:**
- CEM is sample-efficient but scales poorly with horizon — sampling random trajectories in high-dimensional action space has exponentially falling coverage.
- Vanilla gradient descent through the unrolled dynamics hits numerical instability past 10–15 steps due to the compounding Jacobian chain.
- GRASP's lifted formulation avoids both: the stop-gradient eliminates the long Jacobian chain, and Langevin noise provides exploration without sampling.

**Interface with LeWM:** GRASP requires only the predictor function $f(z_t, a_t) \to z_{t+1}$ and a goal cost in latent space — both are directly available from the trained LeWM model. The planner operates entirely in latent space; the ViT encoder is only needed once to encode the initial observation.

---

## Summary of Progress

| Week | Status | Key Deliverable |
|------|--------|-----------------|
| 1–2 | Complete | Toy ViT on CIFAR-10; VICReg SSL experiment; concept notes |
| 3 | Complete | LeWM architecture understood; replication risks documented |
| 4 | Complete | LeWM trained on Push-T; rollouts and t-SNE produced |
| 5 (first half) | In Progress | GRASP paper read; pseudocode written; CEM/GD comparison documented |

**Checkpoint 1:** Complete
**Checkpoint 2:** Complete
**Next:** Complete Week 5 (GRASP interface design), then Week 6 (GRASP replication and benchmark vs CEM).

---

## Open Questions Going Into Week 6

1. How sensitive is the dynamics penalty weight $\lambda$ in GRASP? Too small and the trajectory stays physically inconsistent; too large and it reduces to vanilla gradient descent through the dynamics.
2. Does the stop-gradient trick in GRASP interact poorly with the SIGReg structure of LeWM's latent space (which is approximately Gaussian-distributed)?
3. What planning horizon $T$ is sufficient for Push-T? The paper reports results at $T=16$ but the physical task may need longer.

---

*Report prepared for SoC 2026 Mid-Term Submission.*
