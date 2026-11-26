# A JEPA world model for tinyworldformer: a study guide

This is a guide for building a latent-space (JEPA-style) world model in this repo by hand. It doesn't contain the implementation. It explains what each piece is for, which parts of the existing code to reuse, what to build at each stage, how to tell whether it worked, and the questions to answer before moving on.

Take it slowly. Each stage ends with something you can measure, so you always know where you stand.

---

## 0. The idea in one page

The current world model is **generative**. It predicts every cell of the next frame:

```
frame_t, action ──► looped transformer ──► per-cell logits ──► decode() ──► frame_{t+1}
                                              (cross-entropy against the real next frame)
```

A **JEPA** (Joint-Embedding Predictive Architecture) predicts the *representation* of the next frame instead of the frame itself:

```
frame_t     ──► Encoder E ──► z_t ─┐
                                   ├─► Predictor P ──► ẑ_{t+1}
action_t   ────────────────────────┘                     │
                                                         │  loss = distance(ẑ_{t+1}, z_{t+1})
frame_{t+1} ──► Target encoder E' ──► z_{t+1} ───────────┘  (no gradient through E')
```

- Nothing is decoded during training. The target is pulled *into* latent space by encoding it, and the comparison happens there.
- "JEPA" says what is predicted, not which network does it. Both E and P can be transformers. Here P will become the looped block.
- **Collapse** is the core problem. If E and P are trained only on this loss, mapping every frame to the same constant vector gives zero loss. The pixel model can't cheat like this, because it has to reconstruct the frame. A JEPA needs something extra (section 2).
- For **multi-step rollouts** you feed ẑ back into P, so P's outputs have to stay in the same space as E's outputs. One-step training doesn't guarantee that, which is why stage 3 exists.

What you gain: no 184 KB per-cell score buffer on the chip, no hand-written decoding rules, and the model chooses what is worth predicting.
What you lose: you can no longer look at the dream directly. Probes and a stop-gradient decoder (stages 1 and 4) give that back.

---

## 1. Background reading

Read these roughly in order. You don't need every detail, only the parts noted.

| paper | read it for |
|---|---|
| LeCun, *A Path Towards Autonomous Machine Intelligence* (2022) | Why JEPA at all: predicting in representation space vs. pixel space, and energy-based framing. Skim sections on JEPA and H-JEPA. |
| Grill et al., *BYOL* (2020) | The EMA target + stop-gradient trick, and the predictor asymmetry. |
| Bardes, Ponce & LeCun, *VICReg* (2022) | The variance / invariance / covariance regularizer. Short and very readable; the loss is ~15 lines. |
| Assran et al., *I-JEPA* (2023) | JEPA on images with a transformer encoder and predictor. Look at how the predictor takes target positions as input. |
| Bardes et al., *V-JEPA* (2024) and *V-JEPA 2* (2025) | Video JEPA, and in V-JEPA 2 the action-conditioned variant (V-JEPA 2-AC): teacher forcing plus a rollout loss, and planning by searching actions to reach a goal latent. |
| Balestriero & LeCun, *LeJEPA* (2025) | SIGReg: pushing embeddings toward an isotropic Gaussian, without EMA. Check the exact formulation in the paper. |
| LeWorldModel | The paper you mentioned. Check how it combines a JEPA world model with SIGReg end to end; don't rely on second-hand summaries (including the earlier conversation). |
| Hansen et al., *TD-MPC2* (2024) | A latent world model with reward and value heads, used for MPC. Good for stage 5+. |
| Zhou et al., *DINO-WM* (2024) | Planning in the latent space of a frozen pretrained encoder. A useful contrast: what if E is not trained at all? |
| Sobal et al., *PLDM* (2025) | JEPA-style latent dynamics trained with VICReg-like terms, evaluated for planning from offline data. Close to what you're doing here. |
| Dehghani et al., *Universal Transformers* (2018) | The looped / weight-shared transformer idea. |

Questions to be able to answer after reading:
1. Why doesn't BYOL collapse even though nothing explicitly forbids it? (There's no fully satisfying answer; know the main arguments.)
2. What does each of VICReg's three terms prevent?
3. In V-JEPA 2-AC, what's the difference between the teacher-forcing loss and the rollout loss, and why have both?

---

## 2. Collapse and how to prevent it

This deserves its own section because it's the thing most likely to waste your evenings.

**Kinds of collapse**

- *Complete collapse*: all embeddings are the same vector. The loss goes to ~0. Easy to spot.
- *Dimensional collapse*: embeddings live in a low-dimensional subspace. Some dimensions die, the rest look fine, and the loss looks good. Easy to miss.

**Two families of fixes**

| approach | how | notes |
|---|---|---|
| EMA target + stop-grad | E' = moving average of E (e.g. momentum 0.99→0.999); no gradient through E' | What I-JEPA and V-JEPA use. Works, but sensitive to the momentum schedule and the predictor's size. |
| Explicit regularizer | Add a term on the *batch* of embeddings: VICReg (variance hinge + covariance penalty) or SIGReg (match an isotropic Gaussian along random 1D projections) | Trains end to end without EMA (E' = E with stop-grad, or no stop-grad). More hyperparameters, but easier to reason about. |

Pick one for stage 1. **VICReg is the easiest to write and debug yourself.** SIGReg is a good second experiment once the pipeline works.

**Metrics to log from day one** (not only the loss):

- per-dimension std of z across the batch (min, mean). A dimension with std ≈ 0 is dead.
- effective rank of the batch covariance: `exp(entropy(eigvals / eigvals.sum()))`. Compare it to d.
- mean cosine similarity between random pairs of embeddings. Close to 1 means collapse.
- probe accuracy (section 4, stage 1). This is the metric to trust.

> A low prediction loss with a collapsing effective rank is the classic failure. Trust the probes, not the loss.

**Exercise:** before adding any regularizer, train with the bare prediction loss and watch it collapse. Seeing it happen once makes everything else make sense.

---

## 3. Map of the repo: what to reuse

You don't need to touch the games, the data pipeline or the Rust code. These are the pieces you'll build on:

| file | what's there | how you'll use it |
|---|---|---|
| `src/tinyworldformer/games/__init__.py` | `Game` registry: grid size `H, W`, vocab `V`, actions `A`, patch size, `T` tokens, `SUB` cells per patch | Shapes for the encoder input. `get("pong")`. |
| `src/tinyworldformer/games/<game>.py` | `reset`, `step`, `render`, and **`read(grid) -> State`** | `read` is your ground truth for probes. Pong's `State` has `bx, by, dx, dy, player, cpu, score, lost`; Flappy's has `y, v, pipes, next_gap, ...`. |
| `src/tinyworldformer/training/data.py` | Records transitions to `data/<game>/{train,val}.npz` | Use as is. The split is by episode, and each row has `episode` and `t`, so you can rebuild contiguous k-step windows for stage 3. |
| `src/tinyworldformer/training/dataset.py` | `Transitions(path)`: loads the npz, adds `reward_cls` | Use as is, or copy `to_device` from `train.py`. |
| `src/tinyworldformer/training/model.py` | `WorldModel.embed` (per-sub-cell token tables + position + action), `patchify`/`unpatchify`, `decode` | `embed` is a ready-made input layer for your encoder. `decode` turns cell logits back into a frame, which you'll reuse in stage 4. |
| `src/tinyworldformer/rustexport/qat.py` | `LoopedBlock(d, heads, ff, loops)`, called as `block(x, i)` | Your predictor block. Leave `ActQuant.enabled = False` (the default) and it's plain float. |
| `src/tinyworldformer/training/train.py` | `losses` (per-loop supervision), `evaluate` (exact frames per loop), the training loop | Your template for the training script: AdamW, warmup + cosine schedule, `torch.compile`, periodic eval. |
| `src/tinyworldformer/training/evalwm.py` | Dream checks: read the state back off dreamed frames and replay the real rules | Reused in stage 4 once you have a decoder. |
| `src/tinyworldformer/training/streamx.py` | `StreamAC`, `RealEnv`, `DreamEnv`, `features(game)` | Stage 5: a `LatentDreamEnv` and an agent that reads latents instead of `observe_*` features. |

Read `model.py` and `train.py` end to end before starting. They're short, and the per-loop forward pass is the pattern you'll copy:

```python
inp = self.embed(grid, action)
x = torch.zeros_like(inp)
for i in range(loops):
    x = self.block(x + inp, i)     # input re-injected before every pass
    outs.append(heads(norm(x), i))  # every pass is supervised
```

**Suggested layout** for your code, so it stays separate from the original:

```
src/tinyworldformer/jepa/
    encoder.py      # E: grid -> latent tokens
    predictor.py    # P: latent tokens + action -> next latent tokens (looped in stage 2)
    losses.py       # prediction loss, VICReg / SIGReg, collapse metrics
    probes.py       # read() -> probe targets, linear probe training and eval
    train.py        # training script
    decoder.py      # stage 4
tests/test_jepa.py
```

---

## 4. The stages

Each stage lists the goal, what to build, the design decisions you need to make yourself, how to check it, and what can go wrong.

### Stage 0: reproduce the baseline

**Goal:** know the data pipeline and have numbers to compare against.

```bash
uv sync
uv run python -m tinyworldformer.training.data --game pong --transitions 500000 --varied 0.3
uv run python -m tinyworldformer.training.train --data data/pong --d 48 --heads 3 --ff 96 --steps 10000 --out models/pong_wm.pt
uv run python -m tinyworldformer.training.evalwm --ckpt models/pong_wm.pt
uv run pytest tests/test_model.py
```

Do the same for Flappy. Fewer transitions and steps than the README are fine for a baseline.

**Things to do while it trains:**
- Load a batch from `data/pong/train.npz` and print a `grid`. Find the ball and the paddles by eye.
- Call `pong.read(grid)` on a few frames and compare it with what you see.
- Find the frames where `random` is True. What happened in them?
- Count parameters and write down exact-frame accuracy per loop. This is your baseline table.

**Check:** you can explain every tensor shape in `WorldModel.forward` and `losses`.

---

### Stage 1: a minimal JEPA with a plain predictor

**Goal:** an encoder whose latents contain the game state, without collapse.

**Build:**
1. **Encoder E**: `grid (B,H,W) -> z (B,T,d)`. Start from the same token embedding as `WorldModel.embed` (without the action), then 1–2 ordinary transformer blocks. A non-looped `LoopedBlock` called with `i=0` works.
2. **Predictor P**: `(z (B,T,d), action) -> ẑ (B,T,d)`. Add an action embedding to every token (as the pixel model does), then 1–2 blocks, then a linear projection.
3. **Loss**: distance between ẑ and `E(next_grid)` (with stop-grad on the target), plus VICReg on the latents.
4. **Probes** (`probes.py`): freeze E, then train a linear layer from `z` to each field of `read(grid)`. Treat positions as classification (one class per row/column) and headings as classes too. Evaluate on `val.npz`.

**Decisions to make (and write down why):**
- *Token latents `(T,d)` or one pooled vector `(d)`?* Tokens keep spatial structure and let you reuse `LoopedBlock` as the predictor. A pooled vector is what TD-MPC uses and is far smaller. Start with tokens; try pooled later as an experiment.
- *Which distance?* MSE, smooth L1, or cosine after normalization. I-JEPA uses L2 / V-JEPA uses L1. Does it matter here?
- *Where to apply VICReg?* On each token's vector across the batch, on the pooled vector, or both? Variance per dimension across `B*T` samples is the simplest.
- *Same encoder for the target, with stop-grad, or EMA copy?* With VICReg you can use the same E plus stop-grad. Try both if you're curious.
- *What should the probe read from?* `z_t` (does the encoder see the state?) and `ẑ_{t+1}` probed against `read(next_grid)` (does the predictor know what happens?). These are different questions; report both.

**Check:**
- Collapse metrics (section 2) are healthy and stable.
- Linear probe on `z_t` recovers ball position and paddle positions on Pong at close to 100%. Heading is harder; see whether it gets there.
- Probe on `ẑ_{t+1}` is close to the probe on `z_{t+1}`.
- Baseline comparison: a probe on a **randomly initialized, untrained** encoder. You need to beat that by a lot, or the probe is doing the work, not the encoder.

**Pitfalls:**
- Random events (a new serve, a new gap height) can't be predicted from `(frame, action)`. A deterministic predictor will output something like the average of the possible outcomes. Evaluate predictor probes with `random == False` frames only, as `train.py: evaluate` does.
- A probe that's too strong (an MLP) can read information out of almost anything. Keep probes linear.

**Tests to write:** encoder output shape; predictor output shape; VICReg loss is ~0 for whitened random data and large for a constant batch; a constant encoder gets an effective rank of ~1.

**Experiment queue (after the stage 1 baseline runs):**

1. **Predict the change, not the whole latent.** Most patches don't change between frames, so "next latent = this latent" is already almost right. Today the predictor has to *learn* that identity: its residual stream starts at `z + action`, but the final `norm` and `out` layers sit between that and the output. With `return z + self.out(self.norm(x))`, copying is free (`out` ≈ 0) and all capacity goes to what changes: the ball, the paddles, the serve.
   - Compare: loss curve, `pred_fit` / `pred_transfer` on the moving fields (ball, paddle), and step time to reach the same probe accuracy.
   - Watch for: the encoder making the moving things *invisible* in z, so that copying is perfect. VICReg doesn't stop this (the walls and HUD can supply all the variance). The `z` and `pred_transfer` probes on the ball fields are the check.
   - **Don't confuse this with weighting the loss by changed cells.** The README records that weighting the pixel model's loss by "this cell changed" biased it toward predicting change: it drew two balls and broke two bricks. Predicting a delta changes the *parameterization* (what's easy to output), not the *loss* (what counts as an error), so that bias doesn't apply. If you do try changed-cell weighting later, follow the repo's fix and weight by regions picked from the *input* frame (`training/train.py: focus`), never from the target.
2. **MSE vs. smooth L1** (`prediction_loss(kind=..., beta=0.1)`): mostly matters once targets contain unpredictable events. Try it on random-event rows first, then on the rover.

---

### Stage 2: make the predictor looped

**Goal:** see whether the anytime property survives in latent space. This is where you learn about looped transformers.

**Build:** replace P with one `LoopedBlock` applied `loops` times, with the input re-injected before every pass, and a latent loss after **every** pass (the per-loop supervision pattern from `model.py`).

**Decisions:**
- Should the encoder be looped too? (It runs once per real observation, so it's less important for cost. Keep it plain at first.)
- Per-loop loss weights: equal, or increasing with the loop index? The pixel model uses equal weights.
- Is the input to each pass `x + inp` where `inp = z_t + action`? What happens if you don't re-inject the input?

**Check:**
- A table like the README's, but in latent space: per loop, prediction loss and predictor-probe accuracy on `ẑ_{t+1}`.
- Does loop 1 → loop 4 improve monotonically? Does a 4-loop-trained model at 2 loops match a model trained with 2 loops?
- Parameter count and multiply-adds vs. the stage-1 predictor.

**Experiments worth trying:**
- Train with loops=4, evaluate at 1–6. What happens past the trained count?
- Measure loop-to-loop disagreement `‖ẑ^{(3)} − ẑ^{(2)}‖` per example and log it. You'll use it in the "later" stage.

---

### Stage 3: multi-step rollouts

**Goal:** understand drift and compounding error, the central problem of latent world models.

**Build:**
1. A dataset of k-step windows: rows `i .. i+k` are one window if `episode[i] == episode[i+k]` (check that `t` increases by 1 within it). Return `grids (B,k+1,H,W)`, `actions (B,k)`.
2. A rollout loss: start from `E(grid_0)`, apply P with `action_0, action_1, …` feeding each prediction back in, and compare step j with `E(grid_j)` (stop-grad). Sum over j, alongside the one-step (teacher-forced) loss.

**Decisions:**
- k = 2, 4, 8? Longer is more expensive and harder to train early.
- Do you backpropagate through the whole rollout, or detach between steps? (What does each teach the model?)
- Does every step in the rollout use the full loop count, or fewer for far-future steps? (Your MPC idea from the conversation: cheap far-future steps, accurate near-future ones.)

**Check:**
- Plot probe accuracy on `ẑ_{t+j}` vs. j, for a model trained with and without the rollout loss. The gap is the lesson of this stage.
- Track the norm and the collapse metrics of rolled-out latents vs. real encoder latents. Do rollouts drift off the encoder's distribution?

---

### Stage 4: a stop-gradient decoder and read-back checks

**Goal:** look at the dream again and verify it with the real rules, without letting the decoder shape the latent.

**Build:**
1. A small decoder `D: z (B,T,d) -> cell logits (B,T,SUB,V)`, the same shape the pixel model's `cell_head` outputs. Train it on `z.detach()`, with the same cross-entropy setup as `train.py: losses`.
2. Decode rolled-out latents with the existing `decode()` and feed the frames into the `evalwm.py` checks.

**Check:**
- Exact-frame accuracy of `D(E(grid))` (pure reconstruction) vs. `D(P(E(grid), a))` (prediction). If reconstruction is poor, the encoder threw information away; if only prediction is poor, the predictor is the problem.
- The dream checks from the README's "checking the world model" table, for the JEPA model next to the pixel model.

**Question to think about:** if you *didn't* detach, how would the latent change? (This is the line between a JEPA and an autoencoder world model.)

---

### Stage 5: an agent on the latent

**Goal:** see whether the latent can replace the hand-written `observe_*` features.

**Build:**
1. A `LatentDreamEnv` modelled on `streamx.DreamEnv`: `reset` encodes a real start frame; `step` applies P and returns the new latent. You need reward and done signals, so add a small reward head on the latent (trained like the pixel model's `reward_head`, a few classes from `game.rewards`).
2. A `StreamAC` whose observation is a (pooled or flattened) latent instead of `features(game)`.

**Check:**
- Agent score in the **real** game (`RealEnv`, with E encoding real frames) after training on (a) real latents and (b) the latent dream. Compare with the README's stream-x table.
- Dream exploits: dream score vs. real score, as in the README's Breakout story.

**Pitfall:** `StreamAC` normalizes observations with a running mean/variance. A latent that drifts during the dream will interact with that.

---

### Stage 6: the rover environment, JEPA vs. pixels

**Goal:** test JEPA's main claim, that it ignores what doesn't matter, in a game built for it.

Every cell in the existing games is game state, so the pixel model has nothing to waste capacity on, and the JEPA can only match it. The fix is a new game, `rover`, where the frame contains things that are random and don't matter, and where each kind of difficulty is a separate setting you can turn on and off.

#### What the settings test

Keep these as **separate settings**. If you mix them, you can't tell "the JEPA ignored the dust" apart from "the JEPA blurred the obstacles".

| setting | example | relevant to the game? | can the next frame be predicted? | what it tests |
|---|---|---|---|---|
| `nuisance` | dust specks, flickering floor | no | no | Can the latent ignore randomness that doesn't matter? (JEPA's main claim) |
| `skins` | floor, wall and obstacle patterns | no | yes, fixed within an episode | Does the latent learn what things do, not what they look like? |
| `obstacles` | a rock appears in the way | yes | only the moment it appears | Randomness that matters |
| `slip` | forward sometimes moves 2 cells, or 0 | yes | no | Random dynamics, like wheel slip on a real robot |

`obstacles` and `slip` are **where JEPA is weakest**, not where it shines. A deterministic predictor can't say "a rock might appear here, or there"; it predicts a blurry average in latent space. LeCun's JEPA framing handles this with a latent variable, and the pixel model here handles it by sampling in `decode`. That makes them good experiments. Just go in knowing which side they favour.

#### The clean game (all settings at 0)

Build and test this first. It should be an ordinary game the existing pixel model learns, like Pong.

- **Frame:** 24×24 tokens, patch 4, so 36 tokens, the same model shapes as Flappy. Row 0 is a HUD with the remaining lives. Walls around the border.
- **Robot:** one cell, with its heading in the token (4 tokens), the same trick as the ball in Breakout and Pong.
- **Actions:** forward, turn left, turn right, no-op. Steering a heading instead of moving freely in four directions makes it feel like a rover, and turning takes a step.
- **Crate:** forward into the crate pushes it one cell if the cell behind it is free. Otherwise neither moves.
- **Pad:** one cell. Crate on the pad: reward +1, then crate and pad respawn on random free cells (the game's main random event, like the serve in Pong).
- **Stuck crate:** a crate pushed into a corner (two orthogonal neighbours blocked, not on the pad) can never be moved again. Reward −1, one life lost, crate respawns. This gives the game its −1 reward and a reason to plan ahead.
- **Episode end:** lives at 0, or `MAX_STEPS`.

Why the −1 matters for the repo: `dataset.py` assumes every game's rewards start at −1 (`reward_cls = reward + 1`) and `Game.rewards` is indexed by class, so `rewards=(-1.0, 0.0, 1.0)`.

#### The settings

- **`nuisance`** (0..1): number of dust specks and flicker rate, scaled by the setting.
  - Dust: specks on free floor cells, each doing a random walk. Their own token.
  - Flicker: a share of floor cells randomly switch to an alternate shade for one frame.
- **`skins`**: each episode picks a floor pattern and a wall pattern, **built from a few shared shade tokens** (e.g. 3–4 floor shades, 2 wall shades): plain, checkerboard, horizontal stripes, vertical stripes, dots. Some patterns are **held out** of the training data and used only at test time.
  - Why shared tokens and not one token set per skin: a skin with its own token ids has embeddings that are never trained if it's held out, so the model can't generalize to it at all. And the pixel model can predict a fixed skin by copying the previous frame, so new ids don't test much.
- **`obstacles`** (spawn probability per step): a rock appears on a random free cell. Its age is drawn into its token (e.g. 4 stages), and it vanishes after the last stage. Only the spawn is random; once it's there, the frame shows everything about it, including when it disappears. Obstacles block the robot and the crate, and count as blocked for the stuck-crate rule. Optional: several looks for rocks, from the skin.
- **`slip`** (probability): forward moves 2 cells (if both are free) or 0 cells instead of 1. It depends on the action, like a slipping wheel or a changed payload. Pushes slip with it.

#### The state, `read` and `random`

Follow the existing games: `State` is a frozen dataclass, `grid` is a property that calls `render(state)`, and `read(grid)` inverts it.

- `State` holds the relevant state (robot position and heading, crate, pad, obstacles with their ages, lives) **and** the nuisance (dust positions, which cells flicker this frame, the skin) so `render` stays a pure function of the state.
- **Probes read only the relevant fields.** Write a helper that returns them as a dict of integers so `probes.py` can use it without knowing the game.
- **`random`** marks only relevant randomness: crate/pad respawn, obstacle spawn, and a slip that changed the outcome. **Not dust or flicker**, or every frame would be flagged.
- **`canonical(grid)`**: maps every floor shade, dust and flicker to one `FLOOR` token, every wall shade to `WALL`, and every rock look to its age token. "Exact canonical frames" is then the fair metric for both models. I'd use this rather than a cell mask: it's one function and it reuses the exact-frame evaluation unchanged.

#### Where the settings live

The settings have to reach `reset` and `step`, and each dataset has to remember which settings it was recorded with.

- One option: a frozen `RoverConfig` dataclass stored in `State` (so `step` reads it), passed to `reset(rng, varied, cfg)`. `data.py` gets `--nuisance`, `--skins`, `--obstacles`, `--slip`, and writes the config into the npz next to `game`.
- Name datasets by their settings, e.g. `data/rover_n0.5`, so you never mix them by accident (`train.py: to_device` already refuses mixed games, but not mixed settings).

#### Plugging into the repo

| where | what |
|---|---|
| `games/rover.py` | rules, `render`, `read`, `canonical`, `colorize`, `PALETTE` (look at `pong.py`: about 200 lines) |
| `games/__init__.py` | a `Game(...)` entry. Singletons take the **top token ids**: pad, crate, robot (4 headings). Background tokens (floor shades, walls, dust, rocks, HUD) come first. |
| `games/agents.py` | scripted agents for data: a greedy pusher (BFS to the cell behind the crate, push toward the pad), the same with ε-random moves, and a random agent. Add `"rover"` to `agents_for`. |
| `games/play.py` | a `_play_rover` so you can play it in the terminal. Do this early; playing it finds rule bugs faster than tests. |
| `training/streamx.py` | `observe_rover` features (robot, crate, pad relative positions, heading) for the pixel-model baseline agent |
| `training/evalwm.py` | a `rover_check`: read the state back off dreamed frames and replay the rules, like `pong_check` |
| `tests/test_rover.py` | see below |

Skip `export.py` and the Rust side; they aren't needed for the experiments.

#### Decisions for you

1. **Can the robot drive onto the pad?** If it can, the pad disappears under the robot, the "exactly one pad" singleton rule breaks, and `read` can't find it. Simplest: the pad blocks the robot but not the crate (think of it as a dock). The alternative is 4 extra robot tokens for "robot on pad", like Pac-Man's ghost-over-pellet cell.
2. **What sits under a singleton?** `Game.singletons` has one `under` token per group, used as the background target in the loss. With skins, the real floor under the robot varies. Using one fixed `under` token is fine because the singleton is drawn over it, but think through why.
3. **How many dust specks, and do they have their own token or reuse a floor shade?** Their own token is easier to analyse.
4. **Rock looks from the skin or not?** It multiplies the rock tokens (looks × ages). Start without.
5. **Is every start state solvable?** A crate respawned against a wall can be unpushable toward the pad. Either respawn only away from walls, or accept it and let the stuck-crate rule handle it.
6. **What does `varied` do?** E.g. start with rocks already placed, or crate next to a wall, for data coverage.

#### Tests to write first

- one robot, one crate, one pad in every frame; all tokens < `NUM_TOKENS`
- `read(render(s))` gives back the relevant state, for random states with every setting on
- pushing into a wall moves nothing; pushing a crate into a corner costs a life and respawns it
- crate on the pad: +1, respawn, `random` is set
- with `nuisance=1`, `canonical` of two consecutive frames differs only where relevant things moved
- with every setting at 0, `step` is deterministic given the state

#### The experiments

For each condition, train the pixel model and the JEPA at the **same parameter count**:

| condition | settings |
|---|---|
| clean | all 0 |
| nuisance sweep | `nuisance` 0.25, 0.5, 1 |
| held-out skins | train on some patterns, test on the rest |
| obstacles | `obstacles` on |
| slip | `slip` 0.1, 0.3 |

Measure:
- exact canonical frames (pixel: `decode`; JEPA: the stage 4 decoder)
- probe accuracy on the relevant state, one step and over rollouts vs. horizon (stage 3)
- dream checks with `rover_check`
- stream-x agent score in the real game (stage 5)
- **goal-conditioned planning:** encode a frame with the crate at a target cell, then search action sequences (random shooting or CEM) for the one whose predicted latent ends closest to it. This is the V-JEPA 2-AC style of planning, and the rover supports it naturally.

**Write down what you expect before each run.** Some things to think about:
- Per-cell argmax decoding is itself a way of ignoring dust: dust is unlikely in any single cell, so the pixel model will probably draw none. Its canonical accuracy may stay high. Where does the difference show up, then? Look at its loss, at capacity (equal parameters), and at its inputs: in the dream it sees dust-free frames, in training it saw dusty ones.
- What do the probes on `ẑ_{t+1}` do right after an obstacle spawn or a slip?
- Do held-out skins hurt the encoder, the probes, or the agent?

#### Later variants

- **Momentum:** the crate slides until it hits something, with its velocity drawn into its token. Pushing becomes something you plan ahead for, which makes the loop-count and MPC experiments more interesting.
- **Partial view:** the robot sees only a 7×7 window around itself, like a real sensor. This breaks the "full state in the frame" philosophy and needs memory, so it's a separate project, but a very robotics-relevant one.
- **Longer tasks:** two crates and two pads, or pads filled in order, for the planner/controller idea: one model, more loops for long-range planning, fewer for the next step.
- **Decoys:** rocks that can be driven through. Only fair if something in the frame tells them apart.

---

### Later: loop disagreement as uncertainty

From the conversation: does `‖ẑ^{(L)} − ẑ^{(L−1)}‖` predict the model's actual error? Here you can measure the real error exactly, via probes or decoded frames checked against the rules. Compute the correlation between disagreement and real error per step, especially in states an agent reaches but the data didn't have. If it holds, try penalizing it in the agent's reward (an uncertainty penalty against dream exploits).

---

## 5. Practical habits

- **One change at a time.** Every stage changes one thing relative to the previous one.
- **Keep a lab notebook** (a markdown file is enough): config, metrics, what you expected, what happened.
- **Start on Pong or Flappy.** Their pixel models are essentially solved, so a failure is the JEPA's, not the game's. Doom-lite and Pac-Man come later.
- **Small runs first.** 100k transitions and a few thousand steps answer most questions. Scale up once something works.
- **Seed everything** and run the important comparisons with 2–3 seeds.
- **Skip the microcontroller for now.** `rustexport` will still be there if the latent model turns out to be worth deploying, and the memory win (no per-cell scores) is a good reason to try it later.

## 6. Glossary

| term | meaning |
|---|---|
| encoder E | observation → latent |
| target encoder E' | encodes what you predict; EMA copy of E or E with stop-grad |
| predictor P | latent + action → next latent |
| stop-gradient | use a value in the loss without backpropagating into it (`.detach()`) |
| EMA | exponential moving average of weights: `θ' ← m·θ' + (1−m)·θ` |
| collapse | the encoder throwing information away to make prediction trivially easy |
| effective rank | how many dimensions the embeddings actually use |
| probe | a small (linear) model trained on frozen latents to test what they contain |
| teacher forcing | each step predicted from the real encoded observation |
| rollout loss | each step predicted from the model's own previous prediction |
| per-loop supervision | a loss after every pass of the looped block, so any loop count gives a usable output |
