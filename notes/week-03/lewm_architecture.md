# Week 3 Notes — LeWM Architecture

Paper: *LeWM: Latent-space World Model* (arXiv:2603.19312)

## High-Level Architecture

LeWM is a 15M parameter model with three modules that cleanly separate perception,
prediction, and regularisation:

```
Observation (image + proprioception)
        │
        ▼
  ┌─────────────┐
  │  ViT-Tiny   │  Encoder: maps raw obs to latent z_t ∈ R^D
  │  Encoder    │  ~5M params (patch size 8, D=256, 4 blocks, 4 heads)
  └──────┬──────┘
         │  z_t
         ▼
  ┌─────────────┐
  │ Transformer │  Predictor: (z_t, a_t) → ẑ_{t+1}
  │  Predictor  │  ~10M params (3 Transformer blocks)
  └──────┬──────┘
         │  ẑ_{t+1}
         ▼
      MSE loss with sg(z_{t+1})   ← prediction objective
      SIGReg on {z_t} batch       ← regularisation
```

## Training Loss

```
L = ||ẑ_{t+1} - sg(z_{t+1})||²  +  α · SIGReg({z_t})
```

The stop-gradient on `z_{t+1}` (the encoder output on the *target* side) means
gradients only flow through the predictor, not back through the target encoder.
This is identical in spirit to the BYOL/SimSiam trick — you need *some* asymmetry
between context and target sides to prevent collapse.

## SIGReg and the Cramer-Wold Theorem

**The problem:** If the latent distribution p(z) collapses to a delta function or a
low-dimensional subspace, the predictor can trivially minimise the prediction loss
by always predicting the mean. We need to enforce that {z_t} is "spread out".

**The standard approach** would be to minimise KL(p(z) || N(0,I)), which requires
either a reparameterised VAE (intractable for deterministic encoders) or an adversarial
discriminator (unstable).

**SIGReg's approach:** The Cramer-Wold theorem says that a multivariate distribution is
uniquely characterised by its one-dimensional marginals (projections). So instead of
matching the full D-dimensional distribution, SIGReg:

1. Samples K random unit vectors v₁, ..., v_K ∈ R^D
2. Projects the batch of latents: r_k = {v_k · z_t : z_t in batch}
3. Matches the distribution of r_k to N(0, 1) using a Wasserstein-like distance
4. Averages over the K projections

This is O(B · D · K) — just matrix multiplications. No density estimation, no
discriminator, no reparameterisation.

**Why the two-term loss is sufficient:**
- Prediction loss → latents encode dynamics-relevant information
- SIGReg → latents span a full-rank region of R^D (no collapse, no low-rank subspace)
Together they constrain the encoder to produce a rich, well-distributed representation.

## Stability Design Choices

**Dropout in the predictor (p=0.1):**
Without dropout, the predictor can learn an approximate identity mapping
ẑ_{t+1} ≈ z_t and still achieve low prediction loss (the world doesn't change much
between consecutive frames). Dropout forces it to learn actual dynamics.

**Projection head before SIGReg:**
SIGReg is computed on projected embeddings (z → W·z, a learned linear layer), not
directly on z. This lets the regulariser operate on a normalised subspace without
distorting the main representation. The projection head is thrown away at inference;
only the encoder and predictor are used.

**Stop-gradient on the target side:**
Applied to z_{t+1} (target). This means the encoder only receives gradients from
being a *context* encoder (encoding z_t), not from being a *target* encoder. This
is the key asymmetry. If you remove the stop-gradient, you get symmetric training
which tends to collapse.

## Replication Risks I Identified

| Risk | Impact | Mitigation |
|------|--------|-----------|
| HDF5 key mismatch between HuggingFace upload and reference dataloader | Training crash | Fixed: normalise key names in dataset wrapper |
| SIGReg on unnormalised latents | Loss goes to NaN after ~50 epochs | Checked: reference code normalises before SIGReg |
| Stop-gradient on wrong side (context instead of target) | Immediate divergence | Double-checked against paper Fig 2 |
| Action normalisation off by 2× | Success rate ~20% lower | Reference: action range is [-1, 1] after normalisation |

## Open Questions After Week 3

1. The paper uses ViT-Tiny (4 blocks, 4 heads) as the encoder. Is this underpowered for
   more complex environments? The Push-T environment is relatively low-dimensional, so
   this might not generalise.

2. SIGReg uses K=64 random projections by default. How sensitive is the regularisation
   quality to K? Presumably K << D is fine by the Cramer-Wold theorem, but there should
   be some minimum.

3. The prediction loss uses MSE in the raw latent space, not in a normalised space.
   Latent dimensions can have very different scales — does this cause some dimensions to
   dominate the loss?
