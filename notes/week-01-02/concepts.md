# Week 1–2 Concept Notes

## JEPA (Joint-Embedding Predictive Architecture)

LeCun's core argument is that generative models — models that predict pixels or tokens
— waste representational capacity modelling irrelevant detail. If I ask you to predict
where a thrown ball will land, you don't need to predict the exact texture of the grass
it will hit. But a pixel-predicting model has to. JEPA sidesteps this by predicting in
**embedding space**: given a context patch, predict the *embedding* of a target patch,
not the target patch itself. The encoder can learn to discard unpredictable detail
(texture, lighting) while keeping semantically relevant structure (shape, position,
motion).

The architectural trick that makes this work without collapse is the **stop-gradient /
EMA target encoder**: the context and target encoders share weights initially, but the
target encoder is updated via exponential moving average, not backpropagation. This
prevents the trivially collapsed solution where both encoders output a constant.

**Why latent prediction is better than pixel prediction (LeCun's argument):** The world
is not fully predictable. Predicting pixels forces the model to commit to one plausible
future (or average over them, producing blurry outputs). Predicting in latent space
lets the model capture the *distribution* of plausible futures abstractly, without
hallucinating specific pixel values.

**One criticism I don't fully agree with:** Malcolm Lett argues the stop-gradient /
EMA trick is hand-engineered and lacks theoretical justification for *why* EMA prevents
collapse specifically. I think the empirical evidence is strong enough that the lack of
a clean proof doesn't undermine the approach, but it is a fair point that the mechanism
isn't fully understood.

**What I still don't understand:** How does the predictor avoid mode-averaging when the
future is genuinely multi-modal? If I'm at a T-junction, the "left" and "right" futures
both have valid embeddings, but averaging them would produce a nonsensical embedding.
The I-JEPA paper doesn't fully address this — it trains on static images so the
multi-modal future problem doesn't arise. V-JEPA is more relevant but I haven't read it
yet.

---

## VICReg (Variance–Invariance–Covariance Regularization)

VICReg trains on pairs of augmented views of the same image and enforces three
properties on the batch of embeddings:

**V — Variance:** Every embedding dimension should have standard deviation ≥ 1 across
the batch. If std(dim i) → 0, dimension i has collapsed (every image maps to the same
value in that dimension). The hinge loss `ReLU(1 - std)` pushes it back up.

*If I drop this term:* Within ~10 epochs the embedding dimensions start dying one by
one. t-SNE shows the embeddings shrinking to a blob. I observed this directly in my
ablation — setting μ = 0 caused full collapse by epoch 12.

**I — Invariance:** MSE between the two augmented views. This is the only term that
actually uses the "two views" structure — it forces the encoder to produce similar
embeddings for two versions of the same image.

*If I drop this term:* The encoder produces spread-out embeddings (V and C are
satisfied) but they encode augmentation-specific features rather than semantic content.
A linear probe on these embeddings performs near chance.

**C — Covariance:** Off-diagonal entries of the covariance matrix of the embeddings
should be near zero. Each pair of dimensions should be independent.

*If I drop this term:* The encoder starts encoding the same information in multiple
dimensions — you get a few "active" dimensions and many redundant ones. Singular values
concentrate: s₁/s₁₀ was ~40× in my ablation vs ~4× with the covariance term.

**Connection to Barlow Twins:** Barlow Twins pushes the *cross-correlation matrix* of
two views toward identity. VICReg's variance+covariance terms together push the
*auto-covariance matrix* of one view toward identity. They're doing the same geometric
thing — maximising the volume of the embedding distribution — from slightly different
angles.

---

## Collocation-Based Planning

In **shooting methods**, the optimisation variables are just the actions. To evaluate
a candidate action sequence, you unroll the dynamics model forward and measure the cost
at the end. The gradient path passes through every time step of the rollout.

In **collocation**, both the actions *and* the intermediate states are optimisation
variables. The dynamics constraint (z_{t+1} = f(z_t, a_t)) is imposed as a soft
penalty rather than a hard structure. This means:

- The optimiser can explore states that are physically inconsistent early in
  optimisation, and the penalty gradually pulls the trajectory into consistency.
- The gradient of the action at step t does not have to pass through all previous
  dynamics steps — each step is connected to its neighbours only through the local
  penalty term.

**Why prefer collocation over shooting:** At long horizons, the Jacobian of the
composed dynamics f∘f∘...∘f has eigenvalues that grow or shrink exponentially. This
makes gradient-based shooting unreliable past ~10 steps. Collocation avoids this by
making the connection between time steps local rather than global.

**Where collocation struggles:** The soft penalty introduces a second hyperparameter
(the penalty weight λ). If λ is too small, the optimised trajectory is physically
inconsistent (the constraint is barely active). If λ is too large, the optimiser can't
explore and gets stuck near its initialisation. The λ warmup schedule in GRASP is an
attempt to handle this, but tuning it properly requires some care.

**What I still don't understand:** The relationship between the penalty weight λ and the
Lagrange multiplier in the exact-constraint version. In augmented Lagrangian methods,
the penalty weight is iterated to convergence. GRASP uses a fixed warmup schedule
instead. I'm not sure what guarantees (if any) this provides for constraint satisfaction
at the end of planning.
