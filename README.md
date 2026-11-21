# Foundations of World Models and Stochastic Planning

Seasons of Code 2026 (WnCC, IIT Bombay). Mentor repo: [AaravG42/soc-2026-foundations-of-world-models-stochastic-planning](https://github.com/AaravG42/soc-2026-foundations-of-world-models-stochastic-planning).

The project builds up to replicating two recent papers from Yann LeCun's group:

- **LeWM** ([arXiv:2603.19312](https://arxiv.org/abs/2603.19312)): a compact (~15M parameter) latent-space world model. It has a ViT-Tiny encoder, a Transformer predictor and the SIGReg anti-collapse regularizer.
- **GRASP** ([arXiv:2602.00475](https://arxiv.org/abs/2602.00475)): a gradient-based stochastic planner. It optimizes actions and "virtual" latent states together, treats the dynamics as a soft penalty, stops gradients through state inputs and adds Langevin noise.

The idea is to see (encode observations), predict (roll the world model forward in latent space) and plan (optimize actions against the model) on the Push-T task.

## Progress

| Week | Topic | Status | Main output |
|------|-------|--------|-------------|
| 1–2 | Foundations: ViT, SSL, VICReg, JEPA | Done | Toy ViT on CIFAR-10, VICReg experiment, concept notes |
| 3 | LeWM deep dive | Done | Architecture notes, list of replication risks |
| 4 | LeWM replication | Done | LeWM trained on Push-T, dream rollouts, t-SNE |
| 5 | GRASP deep dive | Done | Pseudocode, Jacobian-stability analysis |
| 6 | GRASP replication | Preliminary | GRASP, CEM and vanilla GD planners with a benchmark |
| 7 | Consolidation | Proposal drafted | Independent research proposal |

### Key results

| Experiment | Result |
|------------|--------|
| Toy ViT, CIFAR-10 (30 epochs, no augmentation) | ~74% test accuracy |
| VICReg linear probe on frozen embeddings | 61%, against 32% for a randomly initialized encoder |
| VICReg without the variance term | Representations collapse within ~10 epochs |
| LeWM on Push-T | 68% success rate |

Preliminary Push-T planner benchmark (50 episodes per method, horizon T = 16):

| Planner | Success rate | Plan time (s) | Settings |
|---------|-------------|---------------|----------|
| GRASP | 71% | 0.38 | 100 steps, λ warmup |
| CEM | 58% | 0.61 | 500 samples, 10 iterations, top-50 |
| Vanilla GD | 34% | 0.22 | 100 steps, no lifting |

Vanilla GD loses useful gradient signal past about 8 steps, which matches the Jacobian-instability argument that motivates GRASP. The full 200-episode benchmark is still to be run.

## Repository layout

```
week-01-02/
  vit_encoder.py          ViT from scratch (patch embedding, MHSA, CLS token), trained on CIFAR-10
  vicreg_ssl.py           VICReg SSL training plus a linear probe (--probe-only probes a random encoder)
week-04/
  train_lewm.py           Downloads Push-T, trains LeWM and saves checkpoints
  visualize.py            Decoded dream rollouts and a t-SNE of the latent space
week-05/
  grasp_analysis.py       Jacobian explosion, the stop-gradient fix, Langevin vs plain GD
week-06/
  grasp_planner.py        GRASP planner on top of a trained LeWM
  cem_planner.py          Cross-Entropy Method baseline
  vanilla_gd_planner.py   Backprop-through-rollout baseline
  benchmark.py            Success rate and planning time for all three planners on Push-T
notes/
  week-01-02/concepts.md          JEPA, VICReg and collocation-based planning
  week-03/lewm_architecture.md    LeWM architecture walkthrough
demo.sh                   Interactive terminal demo (see below)
```

### Documents

| File | Contents |
|------|----------|
| `PoA.md` / `Learning_Plan_Till_Week7.pdf` | Plan of action: weekly topics, tasks, deliverables and reading lists |
| `MidTerm_Submission_till_week6.pdf` | Mid-term report covering Weeks 1–6 (the submitted version) |
| `midterm_report.md`, `midterm_report.tex` | Earlier report sources covering Weeks 1–5.5 |
| `Possible_Proposal_For_Week7.pdf` | Week 7 independent research proposal (top pick: geometry-aware exploration noise for GRASP) |
| `2304.12210v2.pdf` | Balestriero et al., *A Cookbook of Self-Supervised Learning* (reference) |
| `generate_pdf.py` | Renders `midterm_report.md` to PDF with `markdown-pdf` |

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

LeWM training also needs the reference implementation:

```bash
git clone https://github.com/lucas-maes/le-wm && pip install -e le-wm/
```

## Running

```bash
# Weeks 1–2
python week-01-02/vit_encoder.py
python week-01-02/vicreg_ssl.py
python week-01-02/vicreg_ssl.py --probe-only

# Week 4: LeWM on Push-T (dataset defaults to data/pusht/pusht.hdf5)
python week-04/train_lewm.py --epochs 200 --batch-size 256
python week-04/visualize.py --ckpt lewm_final.pt --data data/pusht/pusht.hdf5

# Week 5: GRASP stability analysis
python week-05/grasp_analysis.py

# Week 6: planner benchmark
cd week-06
python benchmark.py --ckpt ../week-04/lewm_final.pt --n-episodes 200
python benchmark.py --ckpt ../week-04/lewm_final.pt --n-episodes 50 --quick
```

## Demo

`demo.sh` runs a seven-section terminal walkthrough: overview, ViT, VICReg, LeWM, why GRASP, a live planner comparison and a summary.

```bash
./demo.sh                     # press Enter to advance
./demo.sh 4                   # start at section 4
AUTO=1 PAUSE=5 ./demo.sh      # advance automatically every 5 s
OPEN_IMAGES=0 ./demo.sh       # don't open image windows
DEMO_PYTHON=/path/to/python ./demo.sh   # interpreter with torch and rich installed
```

The demo writes its helper scripts and outputs to `.demo/`, which git ignores. It needs `rich`, which is not in `requirements.txt`.
