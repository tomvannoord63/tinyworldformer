# JEPA experiments log

One entry per run: what changed, the numbers, what we think it means, and what's next. Stage numbers refer to `docs/jepa-guide.md`. Probe tables use the rows from `jepa/probes.py`: `z` (does the encoder see the state), `pred_fit` and `pred_transfer` (does the predicted next latent carry the next state, and is it in the same space as real latents), `majority` (always guessing the most common class).

Machine: Apple M3 Pro, 36 GB, PyTorch on MPS.

**Scripts.** The diagnostics from Exp 17 on live in `scripts/jepa/` (run from the repo root; `STEPS=50` for a smoke run): `attn_pixel.py`, `pixel_bisect.py`, `share0.py`, `hybrid.py`, `local_measure.py`, with shared helpers in `common.py`. They were rebuilt on 2026-11-26 after the scratchpad they lived in was cleared; `attn_pixel.py`, `share0.py` and `pixel_bisect.py base` reproduce the recorded numbers exactly. The earlier one-off scripts (`crossing.py`, `crossing2.py`, `tokcos.py`, `attn.py`, `smear.py`; Exps 15–17) were lost; their crossing and attention measurements are now `jepa/rollout.py` (`crossings`, `capture_attention`).

---

## Exp 0: pixel-model baselines (stage 0), 2026-11-12

The original world model, for comparison. `training.train --d 48 --heads 3 --ff 96 --steps 10000`, data `--transitions 500000 --varied 0.3` (477k train transitions).

| game | exact frames L1 / L2 / L3 / L4 | rollouts (`evalwm`, 2 loops) | time |
|---|---|---|---|
| Pong | 99.11 / 99.78 / 99.81 / 99.77 % | median 131 steps exact, 48/79 whole episodes | 15 min (compiled) |
| Flappy | 98.78 / 99.49 / 99.44 / 99.33 % | median 11 steps exact, 235/274 whole episodes | 38 min (eager: compile fails on MPS) |

README full runs: Pong 99.45 %, Flappy 100 % at 2 loops. Close enough to serve as baselines.

Notes: Flappy's first attempt died from a Metal out-of-memory error and silently trained on with loss 0. `train.py` now stops on a zero/NaN loss and frees the MPS cache after evaluation.

---

## Exp 1: minimal JEPA, VICReg on tokens (stage 1), 2026-11-12

**Setup.** `jepa.train --data data/pong`, all defaults:
- encoder: token embedding + 2 plain blocks + final RMSNorm (51,984 params)
- predictor: action added to every token + 2 plain blocks + norm + linear (40,272 params)
- d 48, heads 3, ff 96, batch 512, lr 1e-3, 10k steps, cosine schedule
- loss: 25 × MSE(ẑ, detached z_next) + 25 × variance + 1 × covariance, **VICReg over all B × T token vectors**
- 10 min on MPS

**Training metrics.**

| step | pred | var | cov | eff_rank / 48 | cos |
|---|---|---|---|---|---|
| 0 | 1.452 | 0.526 | 0.661 | 8.5 | 0.746 |
| 1000 | 0.035 | 0.000 | 0.388 | 37.7 | 0.045 |
| 2000 | 0.021 | 0.000 | 0.016 | 47.4 | 0.062 |
| 9999 | 0.005 (noisy, 0.0003–0.016) | 0.000 | 0.006 | 47.6 | 0.187 |

By these metrics, a textbook success: full rank, no dead dimensions, small prediction loss.

**Probes.**

| | ball_x | ball_y | ball_dx | ball_dy | paddle | cpu |
|---|---|---|---|---|---|---|
| `z`, random encoder | 0.999 | 1.000 | 0.874 | 0.952 | 1.000 | 1.000 |
| `z`, step 2000 | 0.103 | 0.290 | 0.560 | 0.399 | 1.000 | 1.000 |
| `z`, final | **0.044** | **0.122** | 0.520 | 0.342 | **0.135** | 1.000 |
| `pred_transfer`, final | 0.037 | 0.108 | 0.503 | 0.346 | 0.142 | 0.920 |
| majority | 0.047 | 0.108 | 0.564 | 0.343 | 0.103 | 0.219 |

The encoder **discarded the ball** (gone by step 2000) and later **the player's paddle** (between steps 6000 and 8000). Only the CPU paddle survived.

**Follow-up checks** on the saved model (4,000 val frames, CPU):

| | random init | trained |
|---|---|---|
| share of latent variance that varies with the frame (rest: patch position) | 0.074 | 0.517 |
| eff_rank of the mean-pooled (B, 48) latent | 8.0 | **2.5** |
| eff_rank with each patch position's mean removed | 12.2 | 36.8 |

Extra probes on the trained `z` (20k train / 4k test frames):

| | ball_x | ball_y | paddle | cpu | score | lost |
|---|---|---|---|---|---|---|
| linear | 0.065 | 0.144 | 0.289 | 0.995 | **1.000** | **1.000** |
| MLP (256 hidden) | 0.055 | 0.229 | 0.355 | | | |

**Interpretation.**
- First guess, *the latent only encodes patch position*: **wrong**. About half the variance depends on the frame.
- What it encodes is the **score HUD and the CPU paddle**: slow features. They differ between episodes (so they satisfy VICReg's spread) but rarely change from one step to the next (so they're trivial to predict). The ball changes every step and is the hardest thing to predict, and nothing in the objective requires keeping it. The MLP probe confirms it's gone, not just tangled.
- Known failure mode: Sobal et al. 2022, *Joint Embedding Predictive Architectures Focus on Slow Features*.
- Lesson: **full rank and a low loss said nothing about what was encoded.** The probes caught it. Pooled eff_rank (2.5) would have flagged it from the logs.
- Implication for the rover (stage 6): per-episode **skins are slow features** too, so a trap to test for, not a showcase.

---

## Exp 2: no VICReg (stage 1 collapse exercise), 2026-11-12

**Setup.** As Exp 1 but `--var-w 0 --cov-w 0 --steps 3000` (only the prediction loss and the target detach).

**Training metrics.**

| step | pred | var (not trained) | cov (not trained) | eff_rank / 48 | cos |
|---|---|---|---|---|---|
| 0 | 1.452 | 0.526 | 0.661 | 8.5 | 0.746 |
| 200 | 0.091 | 0.295 | 5.24 | **4.2** | 0.439 |
| 1000 | 0.049 | 0.092 | 8.27 | 9.3 | 0.069 |
| 2999 | 0.004 | 0.054 | 9.72 | 11.2 | 0.085 |

**Probes.**

| | ball_x | ball_y | ball_dx | ball_dy | paddle | cpu |
|---|---|---|---|---|---|---|
| `z`, step 2000 | 0.892 | 0.868 | 0.732 | 0.634 | 0.999 | 1.000 |
| `z`, final | 0.900 | 0.876 | 0.738 | 0.634 | 1.000 | 1.000 |
| `pred_transfer`, final | 0.064 | 0.233 | 0.573 | 0.390 | 0.416 | 0.920 |

**Interpretation.**
- **No complete collapse** within 3,000 steps. Partial dimensional collapse: rank dropped to 4.2, then settled around 11, with large covariance between dimensions. The final RMSNorm (RMS ≈ 1 per vector) rules out the easiest collapse, shrinking to zero.
- **The ball survived far better than in Exp 1** (0.89 vs 0.10 at step 2000). Most likely inertia: the random init already encodes everything (Exp 1 row 1), and the encoder is slowly drifting from it (0.999 → 0.90), not learning to keep the ball.
- **Neither run predicts the ball:** `pred_transfer` ball_x ≈ 0.04–0.06 in both. The JEPA has not yet learned the dynamics that matter.
- Open question: does it keep drifting toward collapse with more steps? (Run 10k to find out.)

---

## Exp 3: VICReg on the pooled latent (stage 1), 2026-11-12

**Setup.** As Exp 1 but `--vicreg-on pooled`: VICReg on `z.mean(1)`, one (48,) vector per frame, instead of all B × T tokens. 10k steps, 10 min. New log diagnostics from this run on: rank and VICReg values for both views, and `frame share`.

**Why.** Exp 1's encoder satisfied token-VICReg with patch position and slow features (the score). On pooled vectors, position averages out, and the score's 36 combinations span at most 35 of 48 dimensions, so score alone can no longer satisfy the loss. Not a guarantee: score × CPU paddle × player paddle is thousands of states, enough without the ball.

**Training metrics.**

| step | pred | pooled var | pooled cov | tokens rank | pooled rank | frame share |
|---|---|---|---|---|---|---|
| 0 | 1.452 | 0.981 | 0.000 | 8.5 | 6.7 | 0.08 |
| 400 | 0.076 | 0.049 | 4.758 | 10.4 | 7.5 | 0.88 |
| 2000 | 0.069 | 0.005 | 0.785 | 33.7 | 30.6 | 0.90 |
| 9999 | 0.047 (noisy, 0.03–0.08) | 0.000 | 0.191 | 42.1 | **43.6** | 0.82 |

At init the pooled variance loss is near its maximum (0.98): 92 % of the variance is patch position, which pooling removes.

**Probes.**

| | ball_x | ball_y | ball_dx | ball_dy | paddle | cpu |
|---|---|---|---|---|---|---|
| `z`, step 2000 | 0.378 | 0.408 | 0.588 | 0.445 | 1.000 | 1.000 |
| `z`, final | **0.158** | 0.304 | 0.602 | 0.448 | **0.999** | 0.999 |
| `pred_fit`, step 2000 | 0.069 | 0.135 | 0.562 | 0.476 | 0.872 | 0.657 |
| `pred_fit`, final | 0.064 | 0.108 | 0.548 | 0.476 | 0.846 | 0.581 |
| `pred_transfer`, final | 0.068 | 0.271 | 0.582 | 0.423 | **0.717** | 0.921 |
| majority | 0.047 | 0.108 | 0.564 | 0.343 | 0.103 | 0.219 |

`pred_transfer` paddle over training: 0.514 → 0.666 → 0.692 → 0.705 → 0.717.

**Comparison with Exp 1 (final).** Pooled rank 43.6 vs 2.5. Frame share 0.82 vs 0.52. `z` paddle 0.999 vs 0.135. `z` ball_x 0.158 vs 0.044. `pred` loss ~0.047 vs ~0.005.

**Interpretation.**
- **The score-only shortcut is gone**: pooled rank 43.6 is well past the 35 that score alone allows, and the latent is mostly about the frame (0.82).
- **The player's paddle is kept, and the predictor learned to move it**: `pred_transfer` paddle climbed steadily to 0.72. The first real dynamics learned by any JEPA run.
- **The ball is still squeezed out, just more slowly**: `z` ball_x 0.378 at step 2000, 0.158 at the end. As predicted by the corrected counting argument: score × paddles is enough to fill 48 dims, so the ball stays optional.
- **The higher prediction loss is a good sign, not a bad one**: Exp 1's low loss came from discarding the hard parts.
- **A chicken-and-egg loop for the ball**: at step 2000 `z` still had some ball (0.378) but `ẑ` almost none (`pred_fit` 0.069). The predictor doesn't carry the ball forward, so the ball shows up as prediction error, and the cheapest fix for the encoder is to drop it. Predicting the change (`ẑ = z + delta`) passes the ball through for free, which might break the loop: Exp 7.

---

## Exp 7: predict the change, with pooled VICReg (stage 1), 2026-11-12

**Setup.** As Exp 3 plus `--delta`: the predictor returns `ẑ = z + out(norm(x))`, with `out` zero-initialized, so step 0 predicts exactly "nothing moves". Run twice with the same seed. The numbers differ in the 3rd–4th digit (step 200 loss 12.3815 vs 12.3897): **MPS is not bit-for-bit deterministic**, so compare runs by trend, not exact values. Tables below are from the second, complete run.

**Why.** Exp 3's chicken-and-egg explanation: the predictor didn't carry the ball forward, so the ball showed up as prediction error, and dropping it was the encoder's cheapest fix. With a delta predictor the ball passes through for free, and only its movement is error.

**Training metrics.**

| step | pred | tokens rank | pooled rank | frame share |
|---|---|---|---|---|
| 0 | **0.0077** (copy baseline, random encoder) | 8.5 | 6.7 | 0.08 |
| 2000 | 0.045 | 29.3 | 27.3 | 0.87 |
| 9999 | 0.030 (noisy, 0.02–0.07) | 33.2 | **36.0** | 0.76 |

**Probes.**

| | ball_x | ball_y | ball_dx | ball_dy | paddle | cpu |
|---|---|---|---|---|---|---|
| `pred_transfer`, step 0 (pure copy) | 0.030 | 0.373 | 0.849 | 0.907 | 0.412 | 0.921 |
| `z`, step 2000 | 0.228 | 0.362 | 0.597 | 0.398 | 1.000 | 0.998 |
| `z`, final | **0.132** | 0.293 | 0.596 | 0.406 | 0.999 | 0.999 |
| `pred_transfer`, step 2000 | 0.087 | 0.314 | 0.594 | 0.383 | 0.668 | 0.920 |
| `pred_transfer`, final | 0.073 | 0.292 | 0.586 | 0.382 | 0.691 | 0.920 |
| majority | 0.047 | 0.108 | 0.564 | 0.343 | 0.103 | 0.219 |

**Comparison with Exp 3 (final).** `z` ball_x 0.132 vs 0.158. `pred_transfer` paddle 0.691 vs 0.717. Pooled rank 36.0 vs 43.6. Frame share 0.76 vs 0.82.

**Interpretation.**
- **The chicken-and-egg explanation is not supported.** Copying was free from step 0 (the copied latent gets the ball's heading right 85–91 % of the time), yet the encoder dropped the ball on the same schedule as Exp 3. The predictor's job was not the bottleneck, at least not in this form.
- Slightly worse than Exp 3 on every measure: lower pooled rank, lower frame share. Possibly copying makes slow features even cheaper (a constant score costs nothing at all with a delta predictor). Not tested.
- Three runs, three changes to the loss and predictor, same outcome: the encoder lets the ball go. Remaining explanations: (1) **encoder side**: the objective never requires the ball; (2) **predictor side**: this predictor can't learn ball dynamics in latent space at all. Encoder and predictor change together in every run so far, so these can't be told apart yet: Exp 9.

---

## Exp 9: frozen random encoder, predictor only (stage 1 diagnostic), 2026-11-13

**Setup.** `--freeze-encoder --delta`: the random, untrained encoder stays fixed (`requires_grad_(False)`, out of the optimizer), VICReg weights 0 (on a frozen z they'd only add a constant; still logged). Only the delta predictor trains. 10k steps, 6.5 min.

**Why.** Exps 1, 3 and 7 all lost the ball, but encoder and predictor trained together, so "the encoder's objective drops the ball" and "this predictor can't learn ball dynamics" couldn't be told apart. A frozen random encoder keeps the ball (`z` ball_x 0.999) and can't drift.

**Training.** Encoder metrics constant throughout (tokens rank 8.5, pooled rank ~7, frame share 0.08), confirming it never moved. The prediction loss is comparable across steps here, because the target no longer shifts:

| step | 0 (copy) | 1000 | 4000 | 9999 |
|---|---|---|---|---|
| pred | 0.0077 | 0.0028 | 0.0019 | 0.0017 |

**Probes.**

| | ball_x | ball_y | ball_dx | ball_dy | paddle | cpu |
|---|---|---|---|---|---|---|
| `pred_transfer`, step 0 (pure copy) | 0.030 | 0.373 | **0.849** | **0.907** | 0.412 | 0.921 |
| `pred_transfer`, step 2000 | 0.505 | 0.589 | 0.694 | 0.567 | 0.998 | 0.921 |
| `pred_transfer`, step 6000 | 0.605 | 0.661 | 0.698 | 0.615 | 0.997 | 0.921 |
| `pred_transfer`, final | **0.613** | **0.669** | 0.680 | 0.620 | **0.997** | 0.921 |
| `pred_fit`, final | 0.720 | 0.714 | 0.797 | 0.704 | 0.974 | 0.819 |
| majority | 0.047 | 0.108 | 0.564 | 0.343 | 0.103 | 0.219 |

**Interpretation.**
- **The predictor can learn ball dynamics in latent space.** `pred_transfer` ball_x 0.61 vs 0.04–0.10 in every trained-encoder run, and the loss fell to 22 % of the copy baseline (0.0017 vs 0.0077): it learned movement, not just copying.
- **Correction (2026-11-13):** with the fixed `pred_fit` (see "Measurement correction" below), this predictor's output holds the next ball position 99 % of the time. The 0.61 below is an *alignment* gap (ẑ not in the form of real latents), not a prediction failure.
- **Second correction (Exp 13):** the current latent alone gives the next ball position 99.7 % of the time, so the 99 % above shows the information was kept, not that ball dynamics were learned. What this predictor demonstrably learned is the action-driven paddle (no-predictor baseline 0.53 → 0.999).
- **So the encoder's objective is the problem**, not the predictor. When the encoder trains, it gives the ball up for slow features before the predictor learns the ball's motion.
- Caveats:
  - **Not a good JEPA**: a frozen random encoder is a fixed, near-linear code of the whole frame (rank 8.5). It ignores nothing. It's a reference point: what a trained encoder should match on the ball while also learning what to ignore.
  - **0.61 is far from the pixel model's 99.8 %**, and it plateaued from step ~6000.
  - **Heading got worse than copying**: ball_dx/dy 0.85/0.91 → 0.68/0.62. Copying gets the heading almost free (it rarely changes), so the predicted latents drift off the space of real latents in a direction the `z` probe reads heading from. That's the stage 3 rollout problem appearing early.

---

## Exp 10: unfreeze from Exp 9 (stage 1), 2026-11-13

**Setup.** `--init models/pong_jepa_frozen.pt --vicreg-on pooled`: start from Exp 9's random encoder and trained delta predictor, then train both with pooled VICReg, as in Exp 7. Same learning rate for both. 10k steps, 10 min.

**Why.** Exp 9 showed the predictor *can* learn the ball when the encoder keeps it. Does training the encoder push the ball out anyway, even with a predictor that already predicts it?

**Training metrics.**

| step | pred | pooled var | tokens rank | pooled rank | frame share |
|---|---|---|---|---|---|
| 0 | 0.0018 | 0.981 | 8.5 | 6.7 | 0.08 |
| 200 | **0.0182** | 0.335 | 11.3 | 2.7 | **0.59** |
| 400 | 0.031 | 0.028 | 13.4 | 9.4 | 0.91 |
| 2000 | 0.042 | 0.012 | 27.4 | 27.3 | 0.87 |
| 9999 | 0.017 (noisy, 0.02–0.06) | 0.001 | 31.1 | 35.0 | 0.76 |

The step-0 loss (24.6) is almost all pooled VICReg (25 × 0.98). Within 200 steps the encoder reorganized: frame share 0.08 → 0.59, prediction loss ×10.

**Probes.**

| | ball_x | ball_y | ball_dx | ball_dy | paddle | cpu |
|---|---|---|---|---|---|---|
| `z`, start | 0.999 | 1.000 | 0.874 | 0.952 | 1.000 | 1.000 |
| `z`, step 2000 | 0.234 | 0.324 | 0.587 | 0.416 | 1.000 | 1.000 |
| `z`, final | **0.237** | 0.326 | 0.623 | 0.386 | 0.996 | 0.998 |
| `pred_transfer`, start | 0.612 | 0.673 | 0.683 | 0.625 | 0.997 | 0.921 |
| `pred_transfer`, step 2000 | 0.106 | 0.285 | 0.577 | 0.388 | 0.513 | 0.920 |
| `pred_transfer`, final | **0.124** | 0.286 | 0.616 | 0.366 | **0.500** | 0.919 |
| `pred_fit`, final | 0.153 | 0.165 | 0.589 | 0.455 | 0.636 | 0.609 |
| majority | 0.047 | 0.108 | 0.564 | 0.343 | 0.103 | 0.219 |

**Interpretation.**
- **Confirmed directly: training the encoder with this objective pushes the ball out, even when the predictor can already predict it.** `z` ball_x 0.999 → 0.234 by step 2000.
- **The ball dropped fast, then held** at ~0.24, unlike Exp 3's slow slide to 0.16. The warm-up left a little more ball (`pred_fit` ball_x 0.153 vs Exp 3's 0.064), but most of the gain from Exp 9 was lost.
- **The paddle stayed in `z` (0.996) but the predictor lost alignment with it**: `pred_transfer` paddle 0.997 → 0.50. As the encoder changed, the predictor's outputs fell off the new latent space and never caught up.
- **Cause not separated yet**: the ball probably left during the VICReg shock in the first few hundred steps (probes ran only every 2000 steps). Either the sudden VICReg push or the steady pull toward slow features could explain it: Exp 10b (slower encoder, probes every 500 steps).

---

## Exp 10b: unfreeze from Exp 9 with a slow encoder (stage 1), 2026-11-13

**Setup.** As Exp 10 plus `--enc-lr-scale 0.1` (the encoder learns at 1/10 the predictor's rate) and `--probe-every 500`.

**Why.** Exp 10 lost the ball during the early VICReg shock or through steady slow-feature pressure. A slow encoder softens the shock; frequent probes show when the ball leaves.

**Training metrics.**

| step | pred | pooled var | pooled cov | tokens rank | pooled rank | frame share |
|---|---|---|---|---|---|---|
| 0 | 0.0018 | 0.981 | 0.000 | 8.5 | 6.7 | 0.08 |
| 200 | 0.0030 | 0.954 | 0.000 | 10.0 | 2.6 | 0.09 |
| 400 | 0.0119 | 0.442 | 3.843 | 9.2 | 1.4 | 0.52 |
| 600 | 0.0211 | 0.190 | 3.973 | 13.1 | 5.2 | 0.74 |
| 9999 | 0.028 | 0.009 | **1.797** | 24.2 | **18.9** | 0.90 |

**Probes** (as logged during the run, with the old `pred_fit`; see the measurement correction below).

| | ball_x | ball_y | paddle |
|---|---|---|---|
| `z`, start | 0.999 | 1.000 | 1.000 |
| `z`, step 500 | 0.878 | 0.843 | 1.000 |
| `z`, step 1000 | 0.824 | 0.683 | 1.000 |
| `z`, final | **0.881** | 0.795 | 1.000 |
| `pred_transfer`, start | 0.612 | 0.673 | 0.997 |
| `pred_transfer`, step 500 | 0.367 | 0.467 | 0.956 |
| `pred_transfer`, final | **0.386** | 0.453 | **0.959** |

**Interpretation.**
- **The slow encoder kept the ball**: `z` ball_x 0.881 vs Exp 10's 0.237. `pred_transfer` paddle 0.959 vs 0.500.
- **When the ball was lost**: between steps 200 and 500, exactly while the frame share jumped (0.09 → 0.52 → 0.74). That's the VICReg shock. Softened tenfold, it cost ~12 points of `z` ball_x instead of ~76. **The shock was the main way the ball got lost in Exp 10.**
- **The price**: VICReg is far from satisfied (pooled rank 18.9, pooled covariance still 1.8 and falling at the end). The encoder may have run out of learning rate (cosine decay × 0.1) rather than reached a stable point.
- Corrected probes (below): the predictor's output holds the next ball position only 53 % of the time (Exp 9: 99 %), so a changing encoder costs prediction content, not just alignment.

---

## Measurement correction: the next-step probes, 2026-11-13

**What was wrong.** `pred_fit` fit its probe on half of the non-random val rows: about 2,400 rows for 1,920 features (40 patches × 48). With more features than rows, the probe overfit and underestimated. The `z` probe always used 20,000 train rows and was fine.

**What changed in `probes.py` and the training log.**
- `pred_fit` now fits on ~20k train rows (non-random) and scores on all non-random val rows, like the `z` probe. `pred_transfer` scores on the same val rows.
- New rows `pred_fit ±1` and `pred_trans ±1`: accuracy within one cell, for position fields only. If much higher than exact, the predicted position is roughly right but smeared (blur).
- New log field `vs copy`: prediction error divided by the error of copying (ẑ = z), over all patches and over the patches holding a moving object (the game's singleton tokens: Pong's ball), plus those patches' share of the remaining error. Comparable across runs even though each run's encoder differs.

**All checkpoints remeasured** (ball_x unless noted):

| checkpoint | `z` | `pred_fit` | `pred_fit` ball_y | `pred_transfer` | `pred_trans ±1` | `pred_fit` paddle | `pred_transfer` paddle |
|---|---|---|---|---|---|---|---|
| random encoder + **untrained** predictor | 0.999 | **0.754** | 0.731 | 0.000 | 0.000 | 0.989 | 0.110 |
| Exp 1 tokens VICReg | 0.080 | 0.061 | 0.200 | 0.039 | 0.152 | 0.250 | 0.066 |
| Exp 2 no VICReg (3k steps) | 0.905 | 0.715 | 0.672 | 0.066 | 0.341 | 0.866 | 0.386 |
| Exp 3 pooled | 0.158 | 0.139 | 0.280 | 0.074 | 0.238 | 0.988 | 0.728 |
| Exp 7 pooled + delta | 0.134 | 0.124 | 0.275 | 0.071 | 0.244 | 0.954 | 0.676 |
| Exp 9 frozen encoder | 0.999 | **0.991** | **0.990** | 0.604 | 0.727 | 0.999 | 0.998 |
| Exp 10 unfrozen | 0.235 | 0.241 | 0.274 | 0.112 | 0.357 | 0.703 | 0.478 |
| Exp 10b unfrozen, slow encoder | 0.877 | 0.533 | 0.495 | 0.387 | 0.691 | 0.997 | 0.960 |

(Small differences from the logged `z` values: MPS non-determinism and the probe's own training.)

**What this changes.**
- **`pred_fit` has a baseline of ~0.75**, not the majority 0.05: an untrained predictor's output is a scrambled function of a latent that contains the current ball, and the next position is within one cell of it. `pred_fit` must beat ~0.75 to show learning. Exp 2's 0.715 doesn't.
- **Correction (Exp 13):** the next point is withdrawn. A probe on the *current* latent, with no predictor, reads the next ball position 99.7 % of the time, so `pred_fit` 0.99 shows the predictor *kept* the information, not that it learned ball dynamics.
- **Exp 9: the predictor does predict the ball** (`pred_fit` 0.99 for ball_x and ball_y, heading 0.93/0.95). The earlier conclusion that "even with the ball in the latent, the predictor is stuck at 0.6" was wrong. **The gap is alignment**: `pred_fit` 0.99 vs `pred_transfer` 0.60. The prediction contains the next state, but not in the form of a real encoder output, so a probe trained on real latents misreads it. This is what matters for rollouts (stage 3), where ẑ is fed back as if it were z.
- **Blur is not the main issue**: `pred_fit ±1` is barely above exact in Exp 9 (0.993 vs 0.991), so the content isn't smeared. `pred_trans ±1` (0.727 vs 0.604) is misalignment showing up as near misses.
- **Likely mechanism for the misalignment** (untested): the probes standardize each of the 1,920 features by its spread across frames. Features that carry the ball vary rarely (the ball is in 1–2 of 40 patches), so their spread is small and standardization amplifies them. An error that's tiny in absolute terms, and that MSE barely penalizes, becomes large where the probe reads. MSE weights every feature equally; the probe cares most about the quiet ones.
- **Unchanged**: Exps 1, 3, 7 and 10 lost the ball from `z`, and their `pred_fit` is low too. The slow-feature conclusions stand.

**Per-patch error, relative to copying** (4,000 non-random val frames; 1.0 = no better than copying):

| checkpoint | ball patches | paddle patches | other patches | ball patches' share of remaining error |
|---|---|---|---|---|
| Exp 9 frozen | 0.27 | 0.01 | 0.99 | 0.78 (they're 3.5 % of patches) |
| Exp 10b slow | 0.41 | 0.13 | 0.07 | 0.44 |
| Exp 10 | 0.22 | 0.20 | 0.09 | 0.09 |

In Exp 9 the remaining MSE sits almost entirely on the ball patches, and given `pred_fit` 0.99, it is mostly misalignment rather than a wrong prediction. (Exp 9's "other" patches barely change, so copying is already right there.)

---

## Exp 12: frozen encoder, standardized prediction loss (stage 1 diagnostic), 2026-11-13

**Setup.** As Exp 9 (`--freeze-encoder --delta`) plus `--pred-loss standardized`: each of the 1,920 features' squared error divided by that feature's variance across the batch, with a floor of 1 % of the mean variance, weights rescaled to average 1. Measured on the frozen encoder: feature variances span ~0.007× to ~17× their mean.

**Why.** Tests the explanation for Exp 9's alignment gap (`pred_fit` 0.99 vs `pred_transfer` 0.60): the probe standardizes features, so errors on quiet (ball-carrying) features are amplified where it reads, while MSE weights all features equally. Training on the probe's scale should close the gap if that's the cause.

**Results.** Encoder metrics (`z`, rank, frame share) can't change in a frozen run, so they're omitted.

| final | Exp 9 (MSE) | Exp 12 (standardized) |
|---|---|---|
| `pred_fit` ball_x / ball_y | 0.991 / 0.990 | 0.993 / 0.989 |
| `pred_transfer` ball_x / ball_y | 0.604 / 0.660 | **0.576 / 0.624** |
| `pred_trans ±1` ball_x | 0.727 | 0.693 |
| `pred_transfer` paddle | 0.998 | **0.866** |
| `vs copy` (plain MSE), all / moving | ~0.22 / ~0.29 | 0.38 / 0.32 |

At step 0 (the zero-initialized delta predictor = pure copy), `pred_trans ±1` ball_x is **0.999**: copying returns the current ball position, which is always within one cell of the next. Trained predictors score lower on this (0.69–0.73): by the real-latent probe's reading, they're worse than not predicting.

**Stale-ball check** (rows where the field moved; does the real-latent probe, applied to ẑ, read the next value, the current one, or something else?):

| checkpoint | ball_x next / current / other | ball_y next / current / other | paddle next / current |
|---|---|---|---|
| Exp 9 frozen, MSE | 0.60 / 0.11 / **0.29** | 0.57 / 0.22 / 0.21 | 1.00 / 0.00 |
| Exp 12 frozen, standardized | 0.57 / 0.11 / **0.32** | 0.51 / 0.25 / 0.24 | 0.78 / **0.22** |
| Exp 10b slow encoder | 0.37 / 0.28 / 0.35 | 0.29 / 0.28 / 0.43 | 0.93 / 0.07 |

**Interpretation.**
- **The standardization explanation is wrong** (at least this version): `pred_transfer` didn't improve, and paddle transfer and plain-MSE error got worse.
- **The standardized loss made the paddle stale** (22 % of moved rows read the old row; Exp 9: 0 %). It down-weights the loud paddle features, so the predictor stopped moving the paddle in a way the probe can read.
- **A stale "ghost" ball is real but minor** in the frozen runs (11 % for ball_x), larger in 10b (28 %).
- **Most misreadings are neither the current nor the next position** (29 % in Exp 9). Hypotheses ruled out so far: blur (`pred_fit ±1` ≈ exact), standardization (this run). Ghost ball explains a minority.
- **`pred_transfer` may be measuring the probe's fragility as much as the predictor's error**: a linear probe over 1,920 standardized features can lean on any feature that happens to correlate with the ball in real latents, and ẑ can break those correlations while keeping the content (`pred_fit` 0.99). The direct test is the one that matters for planning: feed ẑ back in (rollouts, Exp 13).

---

## Exp 13: rollouts of the Exp 9 model (stage 3 measurement), 2026-11-13

**Setup.** No training. `python -m tinyworldformer.jepa.rollout --ckpt models/pong_jepa_frozen.pt`: encode the start frame of k-step windows (consecutive rows of one episode, no random events), apply the predictor to **its own output** with the recorded actions, and probe at horizons 1, 2, 4, 8. 20k train windows (probe fitting), 5k val windows (scoring). 27 s.

New rows: **no predictor** (linear probe fit on the *start* latent, predicting the state at t+h: what's readable about the future with no predictor at all) and **copy** (real-latent probe on the start latent vs the state at t+h).

**Ball_x.**

| | h = 1 | h = 2 | h = 4 | h = 8 |
|---|---|---|---|---|
| content (probe fit on ẑ_h) | 0.995 | 0.991 | 0.977 | 0.954 |
| **no predictor** | **0.997** | **0.997** | **0.997** | **0.997** |
| transfer (real-latent probe on ẑ_h) | 0.620 | 0.269 | 0.014 | 0.041 |
| copy | 0.031 | 0.000 | 0.000 | 0.000 |
| latent error vs copy, moving patches | 0.27 | 0.47 | 0.59 | 0.64 |
| latent error vs copy, all patches | 0.20 | 0.29 | 0.32 | 0.46 |

**Paddle** (depends on the actions, which the start frame doesn't contain).

| | h = 1 | h = 2 | h = 4 | h = 8 |
|---|---|---|---|---|
| content | 0.999 | 0.997 | 0.984 | 0.916 |
| transfer | 0.999 | 0.996 | 0.982 | 0.874 |
| no predictor | 0.533 | 0.474 | 0.382 | 0.285 |

**Interpretation.**
- **The ball's future is linearly readable from the current latent, 8 steps ahead (0.997), with no predictor.** Pong's ball is deterministic given position and heading, both are in its token, and the input layer gives each (cell, heading) its own embedding, so "where will it be in h steps" is a linear readout of the start frame.
- **So `content` / `pred_fit` can't show that the predictor learned ball dynamics**: carrying the start frame's information forward scores the same. **This withdraws the Exp 9 / measurement-correction conclusion "the predictor predicts the ball 99 % of the time"** (see the correction note there).
- **The paddle is a clean test, and the predictor passes it**: 0.53 → 0.999 at h = 1, still 0.92 at h = 8, and it stays in real-latent form (transfer 0.87 at h = 8). A working latent world model for the action-driven part of the game.
- **For the ball, the honest measures (transfer, latent error) show the rollout leaving the space of real latents within 2–4 steps**: transfer 0.62 → 0.27 → chance; error on ball patches 27 % → 64 % of copying's. So the alignment gap does matter in practice. That's what a rollout loss is for: Exp 14.
- **Lesson**: every probe result needs a baseline that answers "could this be read without the thing being tested?". For a predictor, that's "no predictor".
- **Implication for the rover (stage 6)**: Pong's ball is linearly predictable from one frame, which makes it a weak test of learned dynamics. The rover should have dynamics that aren't a linear readout of the current tokens (action-dependent pushes, contact, interactions).

---

## Exp 14: rollout loss, frozen encoder (stage 3), 2026-11-13

**Setup.** As Exp 9 (`--freeze-encoder --delta`, fresh start) plus `--rollout-k 4`: each step also samples 128 windows of 4 consecutive steps, encodes only the first frame, rolls the predictor 4 steps on its own outputs with the recorded actions, and averages the prediction loss against the true future latents. Gradient flows through the whole chain. Weight 1 × `--pred-w`. 10k steps, 13.5 min (≈2× Exp 9 per step). The run ends with the rollout evaluation (`rollout.evaluate`), now automatic. The probe table gained a **no predictor** row.

**Rollouts, Exp 9 (from Exp 13) vs Exp 14.**

| | | h = 1 | h = 2 | h = 4 | h = 8 |
|---|---|---|---|---|---|
| transfer, ball_x | Exp 9 | 0.620 | 0.269 | 0.014 | 0.041 |
| | Exp 14 | 0.588 | 0.278 | 0.012 | 0.039 |
| latent error vs copy, ball patches | Exp 9 | 0.27 | 0.47 | 0.59 | 0.64 |
| | Exp 14 | 0.34 | 0.47 | **0.54** | **0.55** |
| latent error vs copy, all patches | Exp 9 | 0.20 | 0.29 | 0.32 | 0.46 |
| | Exp 14 | 0.25 | 0.28 | **0.27** | **0.29** |
| transfer, paddle | Exp 9 | 0.999 | 0.996 | 0.982 | 0.874 |
| | Exp 14 | 0.999 | 0.999 | **0.999** | **0.996** |

**One-step ball transfer by kind of step** (val, non-random; real-latent probe on ẑ):

| | share of steps | Exp 9 | Exp 14 | Exp 10b (trained encoder) |
|---|---|---|---|---|
| ball stays in its patch, no bounce | 55 % | 0.97 | 0.91 | 0.60 (all non-crossing) |
| **ball crosses into another patch**, no bounce | 38 % | **0.05** | **0.06** | **0.06** (all crossing) |
| bounce, stays in its patch | 5 % | 0.93 | 0.80 | |
| bounce and crosses | 2 % | 0.16 | 0.21 | |
| paddle changes which patches it covers | 29 % | 1.00 | 1.00 | 0.86 |

**Interpretation.**
- **The rollout loss worked for everything except the ball**: long-horizon latent error 0.46 → 0.29 at h = 8, and the paddle stays in real-latent form for all 8 steps (0.874 → 0.996). One-step accuracy dipped slightly, as expected with two losses.
- **Ball transfer is unchanged** because the one-step ball prediction is the bottleneck: ~0.6 per step compounds to ~0.3 at h = 2 and chance by h = 4. Training on rollouts limits the growth of errors; it can't fix a step that's wrong 40 % of the time.
- **The 40 % is almost entirely patch crossings**: the predictor moves the ball within a patch (0.97) and through bounces (0.93), but not from one patch into another (0.05). Crossings are 40 % of steps. A trained encoder (10b) doesn't help (0.06).
- **Writing into a new patch isn't impossible for this predictor**: the paddle changes patches on 29 % of steps at 1.00. But the paddle only moves within one column of 5 patches, and the action (added to every token) tells each patch its direction.
- **Hypothesis**: the predictor lacks a clean sense of which patch is next to which. A crossing needs the destination patch to find the neighbour holding a ball heading toward it, i.e. attention that has learned neighbour relations for 40 patches. The predictor's only position information is what survived the encoder's two random blocks and norm. The pixel world model, with the same attention block, re-adds a clean position vector before every loop (`x + inp`) and handles crossings (99.8 % exact frames). Test: Exp 15. **Refuted by Exp 15.**

---

## Exp 15: predictor position vectors (stage 3), 2026-11-13

**Setup.** As Exp 14 (`--freeze-encoder --delta --rollout-k 4`) plus `--pred-pos`: the predictor gets its own learned `(T, d)` position table (init `randn * 0.3`, like the encoder's), added to its input next to the action. It is not added to the delta path. 10k steps, 14 min. The flag is saved in `Config` (`pred_pos`, default off), so older checkpoints still load.

**Result: no change on the ball.**

| | h = 1 | h = 2 | h = 4 | h = 8 |
|---|---|---|---|---|
| transfer ball_x, Exp 14 | 0.588 | 0.278 | 0.012 | 0.039 |
| transfer ball_x, Exp 15 | 0.611 | 0.296 | 0.020 | 0.037 |
| latent error vs copy (all), Exp 15 | 0.24 | 0.27 | 0.27 | 0.28 |

The paddle stayed at 1.00 through h = 8.

**One-step ball transfer by kind of step.** These numbers come from the saved script `crossing.py`. Its split differs from the Exp 14 table: "bounce" here means any change of heading. So compare within this table, not with the one above.

| | share | Exp 14 (x / y) | Exp 15 (x / y) |
|---|---|---|---|
| stays in patch | 55 % | 0.90 / 0.88 | 0.95 / 0.92 |
| **crosses patch** | 38 % | **0.07 / 0.22** | **0.06 / 0.19** |
| bounce, stays | 5 % | 0.80 / 0.70 | 0.89 / 0.73 |
| bounce + cross | 2 % | 0.21 / 0.15 | 0.21 / 0.26 |

**What happens on a crossing** (non-bounce crossing steps, n = 1873):

| | Exp 14 | Exp 15 |
|---|---|---|
| probe reads ball_x as: new (correct) / old / other | 0.07 / 0.31 / 0.62 | 0.06 / 0.24 / 0.70 |
| latent error vs copy, **source** patch (the ball leaves) | 0.20 | 0.17 |
| latent error vs copy, **destination** patch (the ball arrives) | **0.95** | **0.95** |

Crossing-destination patches are 0.95 % of all patch-rows but hold **47 %** of the remaining one-step loss (Exp 15).

**Interpretation.**
- **Position information wasn't what the predictor was missing.** With a clean position table, crossings are unchanged (0.06).
- **The failure is one-sided: the predictor erases but never writes.** It removes the ball from the source patch well (0.17 of copy error) but leaves the destination patch almost exactly as it was (0.95). The ball vanishes: the probe mostly reads "somewhere else" or the old position.
- **It isn't a loss-weighting problem.** Half the remaining loss already sits in those destination patches, so the gradient is asking for the write. Upweighting moving patches (the changed-cell weighting idea) would push in a direction it already pushes. Also, Adam largely normalizes the overall scale.
- **So it's a capability or optimization problem.** Erasing is local: a patch can see its own ball and heading. Writing needs three steps:
  - attention from an empty patch to the right neighbour
  - carrying the ball's position within the patch (16 options) and its heading across
  - an MLP that turns those into the random encoder's code for "ball at this sub-position", which is nonlinear (two attention blocks and a norm)

  The paddle never has to create content from nothing: its destination patches usually already hold part of the paddle, and the action gives the direction to every patch.
- **Next:** test whether more compute per step helps. A deeper plain predictor (Exp 16) is the control for the looped predictor (stage 2). If depth alone doesn't help, the next question is whether this is learnable at all: overfit a small set of crossing steps.

---

## Exp 16: deeper predictor, 4 layers (stage 3), 2026-11-13

**Setup.** As Exp 15 (`--freeze-encoder --delta --pred-pos --rollout-k 4`) plus `--pred-layers 4`. The predictor has 79,920 params (Exp 15: 42,192). 10k steps, 21 min.

**Result: everything local got better; crossings didn't.**

| | Exp 15 | Exp 16 |
|---|---|---|
| ball transfer x, h = 1 / 2 / 4 | 0.611 / 0.296 / 0.020 | 0.619 / 0.325 / 0.030 |
| latent error vs copy (all), h = 1 / 8 | 0.24 / 0.28 | 0.19 / 0.26 |
| stays in patch (x / y) | 0.95 / 0.92 | **0.98 / 0.99** |
| bounce, stays (x / y) | 0.89 / 0.73 | **0.97 / 0.95** |
| **crosses patch** (x / y) | 0.06 / 0.19 | **0.03 / 0.21** |
| source patch, error vs copy | 0.17 | **0.09** |
| destination patch, error vs copy | 0.95 | **0.95** |
| share of remaining loss in crossing destinations | 0.47 | 0.57 |

**Why crossings fail: the predictor's attention is uniform.** These diagnostics are on the Exp 16 checkpoint, using the scripts `crossing2.py` and `tokcos.py`:

| measurement | value |
|---|---|
| change written into the destination patch, as a share of the true change | **0.05** (cosine with the true change 0.38) |
| change written into the source patch | 0.95 (cosine 0.95) |
| attention from destination to source, layers 0–3 (best head) | 0.030 / 0.033 / 0.040 / 0.044; **uniform = 0.025** |
| attention logit spread within a row (std), layer 0 | 0.20, so the largest softmax weight is 0.04 |
| qkv weight norm per row, trained vs init | 0.65 vs ≈ 0.58 (barely moved; *see the correction under Exp 17: a norm comparison doesn't show this*) |
| mean cosine between the 40 tokens of one frame (frozen random encoder) | **0.75**; after subtracting the frame's mean token, **0.05** |
| share of each token's energy in the frame's mean token | **0.75** |

**Interpretation.**
- **The predictor never learned to attend.** Every layer and head spreads attention almost evenly over the 40 patches. In effect, each patch's block is an MLP on its own token plus the frame average. That explains every result since Exp 9:
  - Anything local works (moves within a patch, bounces, erasing the ball from the source patch), and depth made it near-perfect.
  - The paddle works because the action is added to every token, so no attention is needed.
  - The destination patch receives only a 1/40-diluted average saying "a ball is somewhere nearby". Under MSE that becomes a hedged write: 5 % of the change, roughly in the right direction. The ball vanishes.
- **Probable cause: the tokens all look alike.** 75 % of each token's energy is a component shared by all 40 tokens of the frame. Inside the block, RMSNorm keeps this shared part, so the queries and keys of all tokens are nearly the same, the logits barely vary (std 0.2) and the softmax stays flat. The gradient that would sharpen attention scales with the differences between tokens, which are small, so the qkv weights hardly moved in 10k steps.
- **Why the pixel model doesn't have this problem:** its tokens are fresh embedding lookups (different content and position per patch, no shared component), so its attention can specialize.
- **Corrects Exps 14–15.** Attention couldn't use position because it wasn't working at all. Exp 15's position table was added to tokens that were 75 % identical.
- **Next (Exp 17):** center the predictor's input by subtracting the frame's mean token before the blocks, so attention sees the differences between tokens. The delta path still adds the uncentered z, so no information is lost. Success: attention from destination to source well above 0.025, then the destination write and crossing accuracy rise.

---

## Exp 17: centered predictor input (stage 3), 2026-11-13

**Setup.** As Exp 16 plus `--pred-center`: the predictor's blocks see `z - z.mean(1)` (plus the action and position), and the delta path still adds the uncentered `z`. Same predictor size (79,920 params). 10k steps, 21 min.

**Result: no change. The "shared component" explanation from Exp 16 is refuted.**

| | Exp 16 | Exp 17 |
|---|---|---|
| ball transfer x, h = 1 / 2 / 4 | 0.619 / 0.325 / 0.030 | 0.618 / 0.334 / 0.037 |
| latent error vs copy (all), h = 1 / 8 | 0.19 / 0.26 | 0.18 / 0.26 |
| stays in patch / bounce, stays (x) | 0.98 / 0.97 | 0.98 / 0.98 |
| **crosses patch** (x / y) | 0.03 / 0.21 | **0.02 / 0.21** |
| source patch / destination patch, error vs copy | 0.09 / 0.95 | 0.06 / **0.95** |
| destination write, as a share of the true change (cosine) | 0.05 (0.38) | 0.05 (0.27) |
| share of remaining loss in crossing destinations | 0.57 | 0.62 |

**Attention, overall** (script `attn.py`, 512 val frames):

| layer | logit std, Exp 16 → 17 | entropy, Exp 16 → 17 (uniform 3.69) | weight on the ball's patch, Exp 17 |
|---|---|---|---|
| 0 | 0.20 → **0.54** | 3.66 → 3.50 | 0.024 |
| 1 | 0.33 → 0.44 | 3.62 → 3.57 | 0.025 |
| 2 | 0.70 → 0.84 | 3.49 → 3.43 | 0.021 |
| 3 | 1.43 → 1.58 | 3.14 → 3.00 | 0.006 |

Attention from destination to source on crossing steps (best head): 0.034 / 0.036 / 0.037 / 0.013. Uniform is 0.025.

**Reference: the pixel world model** (`models/pong_wm.pt`, script `scripts/jepa/attn_pixel.py`). Same `LoopedBlock`, d 48, 3 heads, ff 96, 4 loops. On 512 crossing steps:

| loop | attn dest → source, best head (mean over heads) | entropy |
|---|---|---|
| 0 | **0.947** (0.657) | 1.09 |
| 1 | 0.957 (0.659) | 1.37 |
| 2 | 0.939 (0.628) | 1.50 |
| 3 | 0.918 (0.599) | 1.56 |

**Is the ball smeared into every token?** (script `smear.py`): a linear probe on **one** token, the top-left patch, with the ball elsewhere.

| input | ball_x | ball_y |
|---|---|---|
| encoder output, token 0 | 0.079 | 0.201 |
| encoder output, token 0 minus the frame mean | 0.134 | 0.290 |
| embedding only (no attention), token 0 | 0.039 | 0.116 |
| majority | 0.045 | 0.108 |

A little smearing, but weak. Token 0 may also pick up ball_y through the player paddle in the same column.

**Interpretation.**
- **Centering did what it was meant to do mechanically**: layer-0 logit spread went from 0.20 to 0.54. **It didn't make attention route.** Attention stays near-uniform, and deeper layers *avoid* the ball's patch (layer 3: 0.006).
- **The routing is learnable by this block**: the pixel model's identical block puts 0.95 of a destination patch's attention on the source patch, from its first loop. Its input embedding also has a large shared component: a zero-layer encoder logs `cos 0.69`, because most patches are empty background. So a shared component doesn't prevent routing, and the Exp 16 "probable cause" was wrong.
- **What still differs between the two:**
  1. The input: clean embeddings, against the output of a random 2-layer encoder.
  2. The objective: cross-entropy on discrete cells, against MSE on a latent produced by a random encoder.
  3. The pixel model re-adds its input at every loop.
- **Correction (Exp 16):** "qkv weight norm 0.65 vs ≈ 0.58, barely moved" doesn't show the weights barely moved. A norm can stay the same while the weights rotate. Comparing with a fresh init (as `attn.py` does) doesn't work either: two independent inits already differ by ≈ √2 × their norm, and that's what it shows (1.4–1.7). The only reliable evidence is the attention itself.
- **Next (Exp 18):** remove difference 1. Use `--enc-layers 0`: the frozen encoder becomes just the embedding plus RMSNorm, the same input as the pixel model. If routing and crossings appear, the random encoder's mixing was the obstacle. If they don't, the cause is the latent MSE objective, and the next test is a hard local attention mask (each patch sees only its 3×3 neighbourhood) to separate *finding* the source from *writing* the content.

---

## Exp 18: frozen zero-layer encoder, the pixel model's input (stage 3), 2026-11-13

**Setup.** As Exp 16 (`--freeze-encoder --delta --pred-pos --pred-layers 4 --rollout-k 4`, no centering) plus `--enc-layers 0`. The frozen encoder is just the token-and-position embedding plus RMSNorm (14,256 params): the pixel model's input, minus the action. 10k steps, 18 min. The crossing breakdown now comes from `rollout.py` (`python -m tinyworldformer.jepa.rollout --ckpt models/pong_jepa_enc0.pt --horizons 1`).

**Result: no change. The encoder's input isn't the cause.**

| | Exp 17 | Exp 18 |
|---|---|---|
| ball transfer x, h = 1 / 2 / 4 | 0.618 / 0.334 / 0.037 | 0.633 / 0.355 / 0.025 |
| stays in patch (x / y) | 0.980 / 0.989 | 0.988 / 0.993 |
| **crosses patch** (x / y) | 0.019 / 0.203 | **0.076 / 0.226** |
| source / destination patch, error vs copy | 0.05 / 0.96 | 0.07 / **0.95** |
| destination write (cosine) | 0.04 (0.28) | 0.05 (0.40) |
| share of the loss in crossing destinations | 62 % | 59 % |
| attention dest → source per layer, best head (uniform 0.025) | 0.034 / 0.037 / 0.037 / 0.015 | 0.030 / 0.029 / 0.045 / 0.051 |

**The pixel model's recipe for Pong** (`training/train.py` defaults; no focus weighting for Pong):

| | pixel Pong model | JEPA, Exps 14–18 |
|---|---|---|
| loss | cross-entropy on each cell | MSE on latents, delta with zero-initialized `out` |
| steps × batch | 30k × 1024 = 31M samples | 10k × 512 = 5M |
| learning rate | 3e-3 (AdamW) | 1e-3 |
| input re-added before every pass | yes (`x + inp`) | no |

**Interpretation.**
- **With the same input as the pixel model, the predictor still doesn't route.** Its attention from destination to source stays at 0.03–0.05; the pixel model's identical block reaches 0.95. Neither the random encoder's mixing nor its shared component explains the failure.
- **What's left is training:** the objective (MSE on latents against cross-entropy on cells), the amount and speed of training (6× fewer samples, 3× lower LR), and re-adding the input at every pass. The likely shape is the plateau from the gradient discussion. A score's gradient is `p_ij (v_j − v̄)·g_i`: diluted by `p_ij` = 1/40 at the start, and only consistent once the source's value carries something the destination's MLP can use, which only happens once routing exists. The per-token solutions take the loss first.
- **Next (Exp 19):** split *finding* the source from *writing* the ball. Use a hard 3×3 local attention mask (`--pred-local`): the source is one of ≤ 9 visible patches, so it starts at ≥ 1/9 of the attention instead of 1/40. If crossings work, the problem is learning where to look (fixes: a local or relative attention bias, or a longer and faster recipe). If they still fail, the problem is writing the content under this objective.

---

## Exp 19: local attention, 3×3 patch neighbourhood (stage 3), 2026-11-13

**Setup.** As Exp 18 (frozen zero-layer encoder, `--delta --pred-pos --pred-layers 4 --rollout-k 4`) plus `--pred-local`. Each predictor block's attention gets an additive mask: 0 within the 3×3 patch neighbourhood, −inf elsewhere (`LocalBlock` in `jepa/predictor.py`; `rustexport/qat.py` untouched). Same parameters as Exp 18. 10k steps, 18 min.

**Result: crossings work. The predictor can write the ball once it doesn't have to find the source.**

| | Exp 18 | Exp 19 |
|---|---|---|
| **crosses patch** (x / y) | 0.076 / 0.226 | **0.546 / 0.614** |
| bounce + cross (x / y) | 0.232 / 0.304 | **0.822 / 0.644** |
| stays in patch (x / y) | 0.988 / 0.993 | 0.981 / 0.990 |
| destination patch, error vs copy | 0.95 | **0.53** |
| destination write (cosine) | 0.05 (0.40) | **0.47 (0.68)** |
| share of the loss in crossing destinations | 59 % | 51 % |
| attn dest → source per layer, best head | 0.030 / 0.029 / 0.045 / 0.051 | **0.187 / 0.219 / 0.302 / 0.539** |
| ball transfer x, h = 1 / 2 / 4 / 8 | 0.633 / 0.355 / 0.025 / 0.032 | **0.819 / 0.649 / 0.380 / 0.192** |
| latent error vs copy (all), h = 1 / 8 | 0.18 / 0.27 | **0.12 / 0.22** |
| cpu transfer, h = 1 / 8 | 0.927 / 0.784 | 0.969 / 0.816 |
| paddle transfer, h = 8 | 0.999 | 1.000 |

The ball's transfer at h = 1 over training: 0.556 (2k), 0.714 (4k), 0.787 (6k), 0.814 (8k), 0.820 (final). Still rising, but slowing.

**Interpretation.**
- **Finding the source was the bottleneck.** Given a 3×3 neighbourhood (the source starts at ≥ 1/9 of the attention instead of 1/40), the predictor learns to route: the best head in the last layer puts 0.54 on the source, against 0.05 unmasked. A uniform spread over 9 patches would be 0.11. The write follows: the destination patch error drops from 0.95 to 0.53, and crossings go from 0.08 to 0.55.
- **So the earlier failure was a learning plateau, not an inability.** This is the plateau from the gradient discussion: with 40 candidates, the gradient toward the right one starts too diluted to get going before the local per-patch solutions take the loss. The latent MSE objective can teach the write; it couldn't teach the search.
- **Long rollouts improve as predicted:** ball transfer at h = 4 goes from chance (0.025) to 0.38. A better one-step crossing compounds through the rollout.
- **My prediction about the CPU paddle was wrong.** I expected the limited reach (4 layers × 1 patch) to hurt it. Instead it improved (h = 1: 0.927 → 0.969). Either Pong's CPU only reacts when the ball is near its side (`REACT_X`), within reach, or the cleaner routing helps everything.
- **Not solved yet:** crossings are at 0.55, against 0.98 within a patch, and 51 % of the remaining loss is still in crossing destinations. The learning curve is flattening but not flat.
- **The mask is a diagnostic, not the answer.** The pixel model learns this routing with full attention. The open question is what lets it escape the plateau: its recipe (6× the samples, 3× the LR), its cross-entropy objective, or re-adding its input before every pass.

---

## Exp 20: the pixel model's recipe, no mask (stage 3), 2026-11-15

**Setup.** As Exp 18 (frozen zero-layer encoder, `--delta --pred-pos --pred-layers 4 --rollout-k 4`, full attention) with the pixel Pong model's training recipe: `--lr 3e-3 --batch 1024 --steps 30000` (31M samples instead of 5M, 3× the learning rate). `models/pong_jepa_recipe.pt`. The attention-to-source line now prints at every probe step (`rollout.crossing_line`).

**Result: a slow creep, not a break. The recipe doesn't explain the gap.**

| | Exp 18 (5M samples) | **Exp 20 (31M, 3× LR)** | Exp 19 (mask, 5M) |
|---|---|---|---|
| **crosses patch** (x / y) | 0.076 / 0.226 | **0.100 / 0.362** | 0.546 / 0.614 |
| bounce + cross (x / y) | 0.232 / 0.304 | 0.329 / 0.438 | 0.822 / 0.644 |
| stays in patch (x / y) | 0.988 / 0.993 | 0.999 / 0.999 | 0.981 / 0.990 |
| destination patch, error vs copy | 0.95 | **0.90** | 0.53 |
| destination write (cosine) | 0.05 (0.40) | 0.08 (0.44) | 0.47 (0.68) |
| share of the loss in crossing destinations | 59 % | **91 %** | 51 % |
| attn dest → source per layer, best head | 0.030 / 0.029 / 0.045 / 0.051 | **0.032 / 0.052 / 0.129 / 0.138** | 0.187 / 0.219 / 0.302 / 0.539 |
| ball transfer x, h = 1 / 2 / 4 / 8 | 0.633 / 0.355 / 0.025 / 0.032 | 0.661 / 0.402 / 0.086 / 0.058 | 0.819 / 0.649 / 0.380 / 0.192 |
| latent error vs copy (all), h = 1 / 8 | 0.18 / 0.27 | 0.12 / 0.20 | 0.12 / 0.22 |
| cpu transfer, h = 1 / 8 | 0.927 / 0.784 | 1.000 / 0.843 | 0.969 / 0.816 |

**Interpretation.**
- **The plateau didn't break.** Six times the samples at three times the learning rate moved the last two layers' attention to the source from 0.05 to 0.13, still far from the mask's 0.54 (on a sixth of the data) and the pixel model's 0.95. Crossings went from 0.08 to 0.10 (x).
- **Everything else got polished instead.** Within-patch moves are now near-perfect (0.999), the CPU paddle at h = 1 is perfect, and overall latent error matches Exp 19. So the crossing destinations now hold 91 % of the remaining loss. The gradient signal for crossings is there and dominates the loss; the model still can't follow it to routing.
- **So it's not (mainly) the amount or speed of training.** What's left between this and the pixel model: the objective (cross-entropy on cells against MSE on latents, delta with a zero-initialized `out`) and the architecture of the passes (one looped block with the input re-added before every pass, against four separate blocks).
- **Next (Exp 21): bisect from the pixel side.** Train the pixel model with *our* short recipe (10k × 512, lr 1e-3, d 48, heads 3, ff 96) and snapshot it every 2k steps. If it still routes, and quickly, the recipe is ruled out completely and the cause is the objective or the pass structure. Its snapshots also show what escaping the plateau looks like over time.

---

## Exp 21: the pixel model under our recipe, then one change at a time (bisect), 2026-11-15

**Setup.** (a) The pixel Pong model (`training/train.py`, d 48, heads 3, ff 96, loops 4) with the JEPA's short recipe: `--steps 10000 --batch 512 --lr 1e-3`, snapshots at 0, 500, 1000, 2000, … (`models/pong_wm_short*.pt`), attention measured per snapshot with `scripts/jepa/attn_pixel.py`. (b) `scripts/jepa/pixel_bisect.py` that trains the same model for 2000 steps (same schedule, no QAT) with **one** change at a time and measures attention dest → source on 512 crossing steps.

**(a) Result: the pixel model routes under our recipe, and fast.** Best head per loop, dest → source:

| step | loop 1 | loop 2 | loop 3 | loop 4 |
|---|---|---|---|---|
| 0 | 0.029 | 0.029 | 0.029 | 0.029 |
| 500 | 0.029 | 0.031 | 0.033 | 0.034 |
| 1000 | 0.953 | 0.967 | 0.907 | 0.822 |
| 2000 | 0.949 | 0.987 | 0.974 | 0.953 |
| 10k | 0.953 | 0.987 | 0.965 | 0.928 |

A jump between steps 500 and 1000, right after the warmup ends, then stable. Routing comes *before* the frame is good (frame accuracy 0.70 at 2000, 0.93 at 10k). In the JEPA the order is reversed: the local solutions come first and routing never does. **The recipe is ruled out.**

**(b) Result: the singleton loss is what makes it route.** The pixel loss has a dedicated term for the ball: the background head predicts the frame with the ball removed, and a separate cross-entropy (weight 2, per frame) asks "which of all positions and headings holds the ball". Attention dest → source, best head per loop:

| variant (one change from the pixel model) | step 500 | step 750 | step 2000 |
|---|---|---|---|
| base (as trained) | 0.11 0.22 0.20 0.18 | 0.91 0.94 0.86 0.74 | 0.97 0.97 0.91 0.83 |
| frozen random embedding (`tok`, `pos`) | 0.05 0.25 0.38 0.38 | 0.36 0.80 0.80 0.67 | 0.70 0.90 0.89 0.81 |
| loss after the last pass only | 0.12 0.57 0.61 0.58 | 0.64 0.95 0.89 0.74 | 0.93 0.99 0.96 0.88 |
| input added once, not before every pass | 0.04 0.08 0.27 0.33 | 0.21 0.87 0.92 0.87 | 0.52 0.99 0.95 0.77 |
| **plain per-cell CE, the ball an ordinary token** | **0.03 0.03 0.03 0.03** | **0.03 0.03 0.03 0.03** | **0.04 0.05 0.05 0.05** |
| plain CE + 2 × CE of the ball's cell, per frame (local softmax) | 0.93 1.00 0.98 0.95 | 0.95 0.97 0.93 0.90 | 0.95 0.95 0.92 0.89 |
| the same with MSE onto one-hot targets | 0.11 0.07 0.06 0.06 | 0.97 0.97 0.96 0.95 | 0.98 0.99 0.99 0.99 |

**Interpretation.**
- **Plain per-cell cross-entropy reproduces the JEPA's failure exactly** (0.03–0.05). The ball's cell is 1 of 640 cells, so it is ~0.2 % of that loss; the gradient that would teach routing is swamped by the local per-cell solutions.
- **Putting the weight back on the ball fixes it, and the form doesn't matter.** A per-frame term on the ball's cell routes by step 500 whether it is a global pointer softmax, a local softmax, or MSE. So it isn't cross-entropy, the global softmax, a learned input embedding, deep supervision or re-adding the input.
- **But this doesn't explain the JEPA yet.** At step 0 (delta, zero `out`) the JEPA already puts **59 %** of its loss on the ball's patches (`scripts/jepa/share0.py`: ball patches are 3.5 % of patches, with the largest per-patch error). Its ball is weighted like `ball_cell`, not like `plain_ce`, and it still doesn't route. Something JEPA-specific blocks it as well. Candidates: the delta with zero-initialized `out`, the rollout loss, or the target being a frozen random latent rather than a learned readout.

**(c) JEPA side: not the delta, not the rollout loss.** Exp 18's config for 2000 steps (cosine over 2000), with one change each, the crossing line at steps 0 / 500 / 1000 / 1500 (`train.py --steps 2000 --probe-every 500`):

| variant | crossings x at 1500 | dest error vs copy | attn dest → source, best head per layer, step 1500 |
|---|---|---|---|
| control (`--delta --rollout-k 4`) | 0.091 | 0.95 | 0.029 0.029 0.031 0.036 |
| no delta (predict ẑ directly, `out` not zero) | 0.104 | 0.96 | 0.029 0.033 0.037 0.041 |
| no rollout loss (`--delta` only) | 0.099 | 0.95 | 0.029 0.028 0.030 0.032 |

All three stay flat, while every routing pixel variant had jumped by step 750. What's left between the JEPA and `ball_cell_mse` (which routes): the **target** (a frozen random latent, d = 48, read through a d → d `out`, against one-hot cells read through a learned 16·V-wide head) and the **predictor's structure** (4 separate blocks on the RMS-normalized z, against one looped block on the raw embedding; the pixel tests changed the loop details one at a time, not this). **Next:** a hybrid, the pixel trunk trained on the JEPA's latent target, to split those two.

**(d) Hybrids: it's the target, and specifically where the weight goes.** `scripts/jepa/hybrid.py`, 2000 steps, same schedule as (b). Attention dest → source, best head per layer or loop:

| variant | step 750 | step 1500 | step 2000 |
|---|---|---|---|
| pixel trunk, JEPA latent target (frozen zero-layer encoder of the next frame, MSE) | 0.04 0.04 0.04 0.04 | 0.04 0.04 0.04 0.04 | 0.04 0.04 0.04 0.04 |
| JEPA predictor (4 blocks on frozen z), pixel `ball_cell_mse` target | 0.03 0.04 0.75 0.48 | 0.03 0.04 0.78 0.49 | 0.03 0.04 0.84 0.48 |
| pixel trunk, latent target without the encoder's RMSNorm (a fixed linear map of the cells) | 0.03 ×4 | 0.03 ×4 | 0.03 ×4 |
| pixel trunk, plain per-cell MSE (no ball weight) | 0.03 0.02 0.02 0.02 | 0.04 0.02 0.02 0.02 | 0.03 0.02 0.02 0.02 |
| pixel trunk, latent target, ball patches (source **and** destination) × 41 | 0.04 ×4 | 0.04 ×4 | 0.04 ×4 |
| pixel trunk, latent target, **destination** patch (holds the ball next frame) × 41 | 0.04 ×4 | **0.62 0.64 0.61 0.59** | 0.64 0.68 0.64 0.62 |
| pixel trunk, latent target, **destination** patch × 1001 | **0.71 0.77 0.69 0.64** | 0.89 0.91 0.85 0.80 | 0.89 0.90 0.85 0.82 |

**Interpretation.**
- **The target decides, not the predictor.** The JEPA's predictor routes when trained on the pixel target; the pixel trunk doesn't route when trained on the latent target.
- **Not the latent's RMSNorm or its compression as such.** The latent target fails like plain per-cell loss does (both unweighted), and a latent target can route once weighted.
- **Weighting the destination works; weighting source and destination together didn't** (in 2000 steps), at a similar share of the loss on the crossing destination (~0.5 for both ×41 runs). The pixel model's singleton term is also destination-only: it scores the ball where it *is* in the next frame. One reading: a heavily weighted source patch rewards the local solutions (erase the ball, hedge in place) as much as routing, and they win the race; a destination-only weight rewards only getting the arrival right, which needs routing. Not tested beyond this.
- **This uses labels.** "The patch holding the ball next frame" is game knowledge, as is the pixel model's singleton loss. A label-free weight such as "patches whose latent changes" can't tell the destination from the source, and is closest to the ×41 source-and-destination run, which failed.

**(e) Testing the competition explanation.** Same hybrid (pixel trunk, latent target), weights per patch. "Destination" = holds the ball in the next frame; "source" = holds it now but not next frame (crossing steps only).

| weights | step 750 | step 1000 | step 2000 |
|---|---|---|---|
| destination × 1001 (from (d)) | 0.71 0.77 0.69 0.64 | 0.88 0.90 0.83 0.78 | 0.89 0.90 0.85 0.82 |
| **destination × 1001 + source × 1001** | 0.04 ×4 | 0.04 ×4 | **0.04 ×4** |
| source × 1001 only | 0.03 0.02 0.02 0.02 | 0.03 0.02 0.02 0.02 | 0.03 0.03 0.03 0.03 |
| both, source weight **off after step 750** | 0.04 ×4 | 0.04 ×4 | 0.14 0.19 0.20 0.21 (rising) |
| destination only, source weight **on from step 1000** | 0.71 0.77 0.69 0.64 | 0.88 0.90 0.83 0.78 | **0.92 0.96 0.95 0.95** |

- **Confirmed: the source's weight blocks routing.** Adding it to the destination weight that routes by step 750 keeps attention at chance through step 2000. Source-only training reaches a low loss (0.015), so the erase is learned easily.
- **It blocks discovery, not maintenance.** Turned on after routing exists, the source weight does no harm (attention even rises to 0.95). So the erase doesn't destroy what the destination reads. Turned off after 750 steps, routing starts to emerge by step 2000, but slower than from scratch: the early phase leaves the model in a state that is slow to leave.
- **So it's an early race.** While the cheap local fix (erase the ball where it was) is being learned, its gradient dominates and the trunk settles into a solution without routing. The unweighted JEPA is in this regime from step 0: source and destination carry about the same error per patch (`share0.py`).

---

## Exp 22: label-free destination weighting with a local predictor (stage 3), 2026-11-24

**Idea.** Exp 21 found that routing is discovered only when the loss is weighted on the ball's destination, not its source. What tells them apart without labels is *who can predict the change*. The ball leaving its patch is predictable from that patch alone; its arrival in an empty patch is only predictable from a neighbour. So: train a **local predictor** (`jepa/local.py`: a per-patch MLP on z + the action, no attention, delta with a zero-initialized last layer), freeze it, and weight the main loss per patch by its error. The weight is high exactly where a patch's future needs context. Nothing knows what a ball is.

**(a) Does the local error separate destinations from sources?** Local predictor on the frozen zero-layer encoder (Exp 18's), batch 512, lr 1e-3, held-out frames without random events. Error = squared distance to the next latent, as a fraction of copy's (ẑ = z):

| kind of patch | share of patches | hidden 96, 3k steps | hidden 96, 20k | **hidden 384, 20k** |
|---|---|---|---|---|
| source (ball leaves) | 0.010 | 0.41 | 0.16 | **0.01** |
| destination (ball arrives) | 0.010 | 0.96 | 0.96 | **0.96** |
| ball stays in its patch | 0.015 | 0.40 | 0.12 | 0.01 |
| other changed (paddles, score) | 0.034 | 0.21 | 0.21 | 0.20 |

With enough capacity, yes, and cleanly: the local predictor gets the ball's departures and in-patch moves almost exactly (0.01), and can do nothing about arrivals (0.96, the hedge). Of its remaining error, 57 % is on destinations (1 % of patches) and 37 % on other changed patches (the CPU paddle reacting to the ball, presumably). The small, short version underfits, which would blur the weight. Saved as `models/pong_local.pt` (hidden 384), script `scripts/jepa/local_measure.py`.

**(b) Does weighting by the local error let routing be discovered?** The Exp 21 hybrid (pixel trunk, latent target, 2000 steps), per-patch loss weight `1 + K · e_local / mean(e_local)` from the frozen local predictor, against the controls. `scripts/jepa/hybrid.py` (`localw1`, `localw10`, controls `latent`, `dest40`). Attention dest → source, best head per loop:

| weight | step 750 | step 1000 | step 1500 | step 2000 |
|---|---|---|---|---|
| none (control) | 0.03 ×4 | 0.03 ×4 | 0.03 0.03 0.04 0.04 | 0.03 0.04 0.04 0.04 |
| destination × 41 (labels) | 0.03 0.04 0.03 0.03 | 0.13 0.15 0.13 0.12 | 0.61 0.68 0.60 0.55 | 0.66 0.73 0.66 0.62 |
| **local error, K = 1 (no labels)** | 0.04 ×4 | 0.18 0.18 0.15 0.14 | 0.58 0.62 0.56 0.52 | **0.74 0.79 0.74 0.71** |
| **local error, K = 10 (no labels)** | 0.26 0.27 0.23 0.21 | **0.77 0.79 0.72 0.67** | 0.87 0.91 0.85 0.81 | **0.88 0.92 0.88 0.85** |

**Result: yes. The label-free weight works as well as the labelled one.** K = 1 matches destination × 41 (it puts about × 59 on destinations and × 2 on sources); K = 10 routes by step 1000, like destination × 1001. The controls reproduce Exp 21.

**Interpretation.**
- **"Weight what can't be predicted locally" is enough to break the plateau.** It reproduces the effect of the pixel model's hand-made singleton loss without knowing about the ball. In this setup the separation comes from the local predictor, not from game knowledge.
- **Caveats.** The local predictor is trained on a frozen encoder; with a trained encoder it would have to keep up (trained alongside, or refreshed). It also weights the other non-local changes (CPU paddle, score), which is probably fine. So far this is the hybrid trunk for 2000 steps, not the JEPA predictor and its full evaluation.
- **Next (Exp 22c):** the real JEPA. Exp 18's config plus the local-error weight in `jepa/train.py`, 10k steps, full rollout evaluation. Watch crossings (Exp 18: 0.08, mask: 0.55) and attention to source.

**(c) The real JEPA.** Exp 18's config (`--freeze-encoder --delta --pred-pos --pred-layers 4 --enc-layers 0 --rollout-k 4`) plus `--local-w 10`: `train.py` first trains the local predictor on the frozen encoder (hidden 384, 20k steps, ~4 min), then weights the one-step and every rollout step's loss per patch. 10k steps, `models/pong_jepa_localw.pt`.

Routing over training (crossing line):

| step | attn dest → source, layers 3 / 4 | dest error vs copy | crossings x / y |
|---|---|---|---|
| 1000 | 0.07 / 0.23 | 0.83 | 0.005 / 0.09 |
| 2000 | **0.81 / 0.74** | 0.25 | 0.16 / 0.71 |
| 5000 | 0.92 / 0.82 | 0.06 | 0.28 / 0.98 |
| 10k | 0.93 / 0.82 | **0.03** | 0.40 / 0.98 |

Final, against Exps 18 and 19:

| | Exp 18 (none) | Exp 19 (mask) | **Exp 22c (local-w 10)** |
|---|---|---|---|
| attn dest → source, last two layers | 0.045 / 0.051 | 0.30 / 0.54 | **0.93 / 0.82** |
| destination error vs copy / write | 0.95 / 0.05 | 0.53 / 0.47 | **0.03 / 0.97 (cosine 0.98)** |
| **source** error vs copy | 0.07 | — | **0.51** |
| crosses patch (x / y) | 0.08 / 0.23 | 0.55 / 0.61 | 0.40 / **0.98** |
| **stays in patch** (x / y) | 0.99 / 0.99 | 0.98 / 0.99 | **0.24 / 0.61** |
| ball transfer x, h = 1 / 2 / 4 / 8 | 0.63 / 0.36 / 0.03 / 0.03 | 0.82 / 0.65 / 0.38 / 0.19 | 0.29 / 0.19 / 0.12 / 0.07 |
| latent error vs copy (all), h = 1 / 8 | 0.18 / 0.27 | 0.12 / 0.22 | 0.76 / 1.42 |
| cpu transfer, h = 1 / 8 | 0.93 / 0.78 | 0.97 / 0.82 | 0.94 / 0.48 |

**Result: routing solved without labels, but the local work broke.** Attention to the source reaches the pixel model's level and the destination write is near-perfect. But the patches the *local* predictor handles got neglected: the source patch is only half erased (error vs copy 0.51, against 0.07 in Exp 18) and in-patch moves fell from 0.99 to 0.24 (x). The weight is ~1 + 10 × 59 ≈ 600 on destinations and ~1 on everything the local predictor gets right, so the main predictor's errors there cost almost nothing.

**Interpretation.** Not ghosts at other candidate patches (my hypothesis during the run) but a stale ball left at the source, next to the correctly written one. That fits the asymmetry: crossings are mostly horizontal (the ball always moves in x), so two balls in neighbouring columns of one row leave y right and x ambiguous. The weight did what it was designed to do (emphasize what needs context) and the cost landed exactly on what doesn't. Exp 21 (e) showed the emphasis is only needed to *discover* routing. **Next (22d):** anneal the weight to 0 after discovery (`--local-anneal 3000 5000`), so plain MSE repairs the local work while routing persists.

---

## Planned: sparse autoencoder on the latent (Exp 11)

**Idea.** Probes only find what we ask about. A sparse autoencoder (SAE) finds features with no labels: a wide dictionary trained to reconstruct the latent using only a few active features at a time. Used in LLM interpretability to find concepts nobody labelled.

**Design.**
- Input: token vectors `z` (48-dim) from a frozen encoder, over many frames. Each token vector is one sample.
- SAE: `f = relu(W_enc (z - b) + b_enc)` with, say, 512 features; reconstruction `ẑ = W_dec f + b`. Loss: MSE(ẑ, z) + λ · L1(f), so few features are active per token. Decoder columns normalized to unit length.
- Read each feature: which frames and patches activate it most, and correlate its activation with `read()` fields per patch (does the ball sit in this patch, its heading, the paddle row, the score digit).

**Questions.**
- Does a "ball here" or "ball heading" feature appear by itself in the frozen random encoder (Exp 9), which we know contains the ball?
- In a trained encoder (Exp 3, 10), what do the features look like: score digits, CPU paddle, patch position? Does that match the slow-feature explanation?
- How many features are dead or always on? (Common SAE failure modes.)

**Where it fits.** A third way to look at the latent, next to probes (questions we choose) and the stage 4 decoder (reconstruct the frame). Can run on any saved checkpoint without retraining.

---

## Next

| # | experiment | question | status |
|---|---|---|---|
| 3 | VICReg on the mean-pooled (B, d) latent | Does removing the score-only shortcut keep the ball? | done: kept the paddle, not the ball |
| 4 | HUD row hidden from the encoder (set to a constant) | Direct test of the slow-feature explanation: does the ball survive without the score to latch onto? | queued |
| 5 | Log pooled eff_rank and frame-variance share during training | Diagnostics that would have caught Exp 1 early | done: every log line now shows both views' rank and VICReg values, plus `frame share` |
| 6 | Inverse dynamics head: predict the action from (z_t, z_next) | Forces the paddle to be encoded (not the ball) | queued |
| 7 | Predict the change: `return z + out(norm(x))`, with pooled VICReg | Does passing the ball through for free break the chicken-and-egg loop (Exp 3)? | done: no |
| 8 | Exp 2 for 10k steps | Does no-VICReg keep drifting toward collapse? | optional |
| 9 | Frozen random encoder, train the predictor only (`--freeze-encoder --delta`) | Can this predictor learn ball dynamics in latent space at all, given a latent that contains the ball (`z` ball_x 0.999)? If `pred_transfer` ball climbs: the encoder's objective is the problem (try per-position VICReg, a reward head, Exp 4). If not: the predictor or the task is. | done: it climbs (0.61), so the encoder's objective |
| 10 | Unfreeze from Exp 9 (`--init models/pong_jepa_frozen.pt --vicreg-on pooled`) | Does training the encoder push the ball out even when the predictor can already predict it? | done: yes, within 2000 steps, then held at ~0.24 |
| 10b | Same with `--enc-lr-scale 0.1 --probe-every 500` | Was it the VICReg shock (a slow encoder softens it) or the steady slow-feature pressure? When does the ball leave? | done: mostly the shock (steps 200–500); ball kept at 0.88 |
| 12 | Frozen encoder, prediction loss weighted per feature by 1 / its spread (`--freeze-encoder --delta`, standardized MSE) | Does weighting the quiet, ball-carrying features close the alignment gap (`pred_fit` 0.99 vs `pred_transfer` 0.60)? Tests the standardization explanation. | done: no; made the paddle stale |
| 13 | Rollout evaluation (stage 3 measurement, no training): roll Exp 9's predictor k = 1, 2, 4, 8 steps on its own outputs with recorded actions; content probe at each horizon | Does the alignment gap matter in practice? If the ball survives several steps, `pred_transfer` was too harsh a test; if it falls apart, train with a rollout loss (stage 3). | done: yes for the ball (transfer at chance by h = 4); the paddle rolls out well. Content probes are uninformative for the ball (no-predictor baseline 0.997) |
| 14 | Rollout loss on the frozen encoder (stage 3 training): one-step loss + loss on k-step rollouts using `rollout.windows` | Does training on its own outputs keep the ball's rollout in real-latent form? Watch transfer and latent error vs copy at h = 2, 4, 8 (Exp 13: 0.27 / 0.01 / 0.04 and 0.47 / 0.59 / 0.64). | done: yes for the paddle and overall error; no for the ball, whose one-step patch crossings fail (0.05) |
| 15 | Predictor gets its own learned position vector per patch (added to its input with the action); frozen encoder, delta, rollout loss | Do patch crossings work once the predictor knows which patch is next to which? Watch crossing accuracy (Exp 14: 0.06) and ball transfer at h = 1, 2, 4. If not: a relative position bias in attention. | done: no (crossings 0.06). The predictor erases the ball from the source patch but doesn't write it into the destination (error vs copy 0.95), and those patches already hold 47 % of the loss |
| 16 | Deeper predictor: `--pred-layers 4` (else as Exp 15) | Is the missing write a compute problem? Watch destination-patch error vs copy (0.95) and crossing accuracy (0.06) with `crossing.py`. This is the control for stage 2: same depth, but separate weights instead of loops. | done: local updates near-perfect, crossings unchanged (0.03). Cause found: the predictor's attention is uniform, because 75 % of every token is a shared frame component |
| 17 | Centered predictor input: subtract the frame's mean token before the blocks (delta still adds the full z); else as Exp 16 | Does attention specialize once tokens differ? Watch attention from destination to source (0.03), destination write (0.05 of the change) and crossings (0.03). | done: no. Logit spread rose but attention still doesn't route. The pixel model's identical block routes at 0.95, so the shared-component explanation is refuted |
| 18 | Frozen zero-layer encoder (`--enc-layers 0`: embedding + RMSNorm, the pixel model's input); predictor as Exp 16, no centering | Is the random encoder's mixing what stops routing, or the latent MSE objective? Watch attention from destination to source (pixel model 0.95, Exp 17 0.03) and crossings. If it fails: a hard 3×3 local attention mask | done: no (attention 0.03–0.05, crossings 0.08). The cause is in training (objective, recipe), not the input |
| 19 | Local attention: `--pred-local` (each patch sees its 3×3 patch neighbourhood); else as Exp 18 | Does the predictor write the ball once finding the source is easy? Watch crossings, destination write and attention to source (now ≥ 1/9 at the start) | done: yes. Crossings 0.08 → 0.55, destination error 0.95 → 0.53, last-layer attention to source 0.54. Finding the source was the bottleneck (a learning plateau) |
| 20 | The pixel model's recipe, no mask: `--lr 3e-3 --batch 1024 --steps 30000` (else as Exp 18) | Does the plateau break by itself with 6× the samples at 3× the LR? Watch attention to source over the run | done: no. Last-layer attention to source 0.05 → 0.14, crossings 0.08 → 0.10; crossing destinations now 91 % of the loss. Not the recipe |
| 21 | The pixel model with the JEPA's short recipe (10k × 512, lr 1e-3, d 48 / heads 3 / ff 96), snapshots every 2k; attention to source per snapshot (`attn_pixel.py`) | Does the pixel model still route under our recipe, and when does its attention to source rise? If yes: the cause is the objective or the pass structure, not the recipe | done: yes, by step 1000. Bisect: routing needs the loss weighted on the ball's destination. Not the recipe, objective form, loop structure, delta, rollout loss or predictor: the pixel trunk on the latent target fails, and routes once the destination patch is weighted |
| 22 | Label-free destination weighting: per-patch loss weight from a frozen local (no-attention) predictor's error | Does weighting what can't be predicted locally break the plateau without labels? | (a), (b): yes in the hybrid. (c) real JEPA: routing found (attention 0.93, destination write 0.97) but the source erase and in-patch moves broke (weight ~1 there vs ~600). Next: (d) anneal the weight after discovery |
| 23 (candidate) | Local mask + the pixel recipe | How high do crossings go when routing is given and training is long? (Exp 19 was still rising) | queued |
| stage 2 | Looped predictor, probes after every loop | Does more compute per step help, and when does the ball's next position appear across loops? | after 21 |
| 11 | Sparse autoencoder on the latent (see "Planned" above) | What features does the latent contain, without choosing them in advance? | planned |
