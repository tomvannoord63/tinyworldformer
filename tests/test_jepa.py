"""Stage 1 JEPA tests. Tests of parts still raising NotImplementedError are skipped, so they
switch on one by one as you write encoder, predictor, losses and jepa_losses."""

import numpy as np
import pytest
import torch

from tinyworldformer import games
from tinyworldformer.jepa import probes
from tinyworldformer.jepa.losses import collapse_metrics, prediction_loss, vicreg
from tinyworldformer.jepa.train import Config, Weights, build, jepa_losses

D = 16


def todo(fn, *args):
    try:
        return fn(*args)
    except NotImplementedError as e:
        pytest.skip(f"not implemented yet: {e}")


def frames(game: str, n: int, seed: int = 0):
    g, rng = games.get(game), np.random.default_rng(seed)
    s = [g.module.reset(rng) for _ in range(n)]
    a = rng.integers(g.A, size=n)
    nxt = [g.module.step(x, int(b), rng)[0] for x, b in zip(s, a)]
    return dict(grid=torch.from_numpy(np.stack([x.grid for x in s])), action=torch.from_numpy(a),
                next_grid=torch.from_numpy(np.stack([x.grid for x in nxt])))


@pytest.mark.parametrize("game", ["pong", "flappy"])
def test_shapes(game):
    g = games.get(game)
    enc, pred = build(Config(game, d=D, heads=2, ff=32))
    b = frames(game, 4)
    z = todo(enc, b["grid"])
    assert z.shape == (4, g.T, D)
    assert todo(pred, z, b["action"]).shape == (4, g.T, D)


def test_prediction_loss_is_zero_for_a_perfect_prediction_and_ignores_the_target_gradient():
    target = torch.randn(4, 10, D, requires_grad=True)
    pred = target.detach().clone().requires_grad_()
    assert todo(prediction_loss, pred, target).item() == pytest.approx(0)
    todo(prediction_loss, pred + 1, target).backward()
    assert target.grad is None and pred.grad is not None


def test_vicreg_punishes_collapse_and_not_spread_out_vectors():
    torch.manual_seed(0)
    spread = torch.randn(4096, D) * 2  # std 2 > gamma, independent dimensions
    var, cov = todo(vicreg, spread)
    assert var.item() == pytest.approx(0, abs=1e-3) and cov.item() < 0.1
    var, _ = vicreg(torch.ones(4096, D))  # everything the same vector
    assert var.item() == pytest.approx(1, abs=1e-2)
    copies = torch.randn(4096, 1).expand(4096, D)  # every dimension the same number
    _, cov = vicreg(copies)
    assert cov.item() > 1


def test_collapse_metrics():
    torch.manual_seed(0)
    m = collapse_metrics(torch.randn(4096, D))
    assert m["eff_rank"] > 0.9 * D and m["dead_dims"] == 0 and abs(m["cos_mean"]) < 0.1
    m = collapse_metrics(torch.randn(4096, 1) * torch.randn(1, D))  # all on one line
    assert m["eff_rank"] < 1.5
    m = collapse_metrics(torch.ones(4096, D) + 1e-6 * torch.randn(4096, D))
    assert m["cos_mean"] > 0.99


@pytest.mark.parametrize("game", ["pong", "flappy"])
def test_probe_targets_are_valid_classes(game):
    b = frames(game, 32)
    y, ok = probes.targets(game, b["grid"].numpy())
    assert ok.all()
    for k, (n, _) in probes.fields(game).items():
        assert ((y[k] >= 0) & (y[k] < n)).all(), k


def test_linear_probe_reads_a_linearly_encoded_field():
    torch.manual_seed(0)
    y = torch.randint(5, (2000,))
    x = torch.nn.functional.one_hot(y, 5).float() @ torch.randn(5, 32) + 0.1 * torch.randn(2000, 32)
    spec = {"f": (5, None)}
    acc = probes.LinearProbes(spec).fit(x[:1500], {"f": y[:1500]}).accuracy(x[1500:], {"f": y[1500:]})
    assert acc["f"] > 0.95


def test_jepa_losses_backpropagate_into_encoder_and_predictor():
    enc, pred = build(Config("pong", d=D, heads=2, ff=32))
    b = frames("pong", 8)
    total, parts, z = todo(jepa_losses, enc, pred, b, Weights())
    assert set(parts) == {"pred", "var", "cov"} and z.shape[-1] == D
    total.backward()
    assert enc.tok.grad is not None and pred.act.grad is not None


def test_vicreg_views_and_frame_share():
    from tinyworldformer.jepa.losses import frame_share, vicreg_view

    torch.manual_seed(0)
    z = torch.randn(32, 10, D)
    assert vicreg_view(z, "tokens").shape == (320, D) and vicreg_view(z, "pooled").shape == (32, D)
    position_only = torch.randn(1, 10, D).expand(32, -1, -1)  # same latent for every frame
    content_only = torch.randn(32, 1, D).expand(-1, 10, -1)  # same latent for every patch
    assert frame_share(position_only) == pytest.approx(0, abs=1e-6)
    assert frame_share(content_only) == pytest.approx(1, abs=0.05)


def test_jepa_losses_with_pooled_vicreg():
    enc, pred = build(Config("pong", d=D, heads=2, ff=32))
    total, parts, _ = jepa_losses(enc, pred, frames("pong", 8), Weights(), "pooled")
    total.backward()
    assert torch.isfinite(total) and enc.tok.grad is not None


def test_delta_predictor_starts_by_copying_and_still_learns():
    enc, pred = build(Config("pong", d=D, heads=2, ff=32, delta=True))
    b = frames("pong", 8)
    z = enc(b["grid"])
    assert torch.equal(pred(z, b["action"]), z)  # step 0: "nothing moves"
    (pred(z, b["action"]) - torch.randn_like(z)).pow(2).mean().backward()
    assert pred.out.weight.grad.abs().sum() > 0  # out learns away from zero


def test_probe_accuracy_within_one_cell():
    probe = probes.LinearProbes({"pos": (10, None), "head": (2, None)})
    probe.mean, probe.std = torch.zeros(4), torch.ones(4)
    probe.lin = torch.nn.Linear(4, 12)
    with torch.no_grad():  # predict class = first feature, heading = second
        probe.lin.weight.zero_(), probe.lin.bias.zero_()
        for c in range(10):
            probe.lin.weight[c, 0], probe.lin.bias[c] = c, -c * c / 2  # argmax_c of c*x - c^2/2 is round(x)
    x = torch.tensor([[3.0, 0, 0, 0], [5.0, 0, 0, 0], [8.0, 0, 0, 0]])
    y = {"pos": torch.tensor([3, 6, 1]), "head": torch.tensor([0, 0, 0])}
    assert probe.accuracy(x, y)["pos"] == pytest.approx(1 / 3)  # exact: only the first
    within = probe.accuracy(x, y, tol=1, only=("pos",))
    assert within == {"pos": pytest.approx(2 / 3)}  # off by one counts; "head" not reported


def test_vs_copy_and_moving_patches():
    from tinyworldformer.jepa.losses import vs_copy
    from tinyworldformer.jepa.train import moving_patches

    torch.manual_seed(0)
    z, z_next = torch.randn(4, 10, D), torch.randn(4, 10, D)
    mask = torch.zeros(4, 10, dtype=torch.bool)
    mask[:, 0] = True
    assert vs_copy(z, z_next, z, mask)["all"] == pytest.approx(1)  # predicting a copy = copying
    assert vs_copy(z, z_next, z_next, mask)["all"] == pytest.approx(0)  # perfect prediction
    b = frames("pong", 4)
    g = games.get("pong")
    m = moving_patches(b, g)
    assert m.shape == (4, g.T) and (m.sum(1) >= 1).all() and (m.sum(1) <= 2).all()  # the ball, now and next


def test_standardized_loss_grades_each_feature_on_its_own_scale():
    torch.manual_seed(0)
    target = torch.randn(512, 1, 2) * torch.tensor([0.1, 10.0])  # feature 0 quiet, feature 1 loud
    assert prediction_loss(target.clone(), target, "standardized").item() == pytest.approx(0)
    off_quiet, off_loud = target.clone(), target.clone()
    off_quiet[..., 0] += 0.5
    off_loud[..., 1] += 0.5
    quiet = prediction_loss(off_quiet, target, "standardized").item()
    loud = prediction_loss(off_loud, target, "standardized").item()
    assert quiet > 50 * loud  # the same absolute miss is a big miss on a quiet feature
    assert prediction_loss(off_quiet, target).item() == pytest.approx(prediction_loss(off_loud, target).item())  # MSE can't tell


def test_windows_stay_inside_one_episode_and_skip_random_events():
    from tinyworldformer.jepa.rollout import windows

    # two episodes: rows 0-4 (t 0..4) and rows 5-7 (t 0..2); row 3 holds a random event
    d = {"action": np.zeros(8), "episode": np.array([0, 0, 0, 0, 0, 1, 1, 1]),
         "t": np.array([0, 1, 2, 3, 4, 0, 1, 2]), "random": np.array([0, 0, 0, 1, 0, 0, 0, 0], bool)}
    assert windows(d, 1, skip_random=False).tolist() == list(range(8))
    assert windows(d, 3, skip_random=False).tolist() == [0, 1, 2, 5]  # 3 and 4 would cross into episode 1
    assert windows(d, 3).tolist() == [0, 5]  # 1 and 2 contain row 3's random event


def test_rollout_one_step_equals_the_predictor_and_feeds_back():
    from tinyworldformer.jepa.rollout import rollout

    torch.manual_seed(0)
    enc, pred = build(Config("pong", d=D, heads=2, ff=32))
    enc.eval(), pred.eval()
    b = frames("pong", 4)
    acts = torch.stack([b["action"], b["action"]], 1)
    out = rollout(enc, pred, b["grid"], acts, keep=[0, 1, 2])
    with torch.no_grad():
        z0 = enc(b["grid"])
        assert torch.allclose(out[0], z0) and torch.allclose(out[1], pred(z0, b["action"]), atol=1e-6)
        assert torch.allclose(out[2], pred(pred(z0, b["action"]), b["action"]), atol=1e-6)  # its own output


def test_rollout_loss_feeds_back_and_trains_the_predictor():
    from tinyworldformer.jepa.train import rollout_loss

    torch.manual_seed(0)
    enc, pred = build(Config("pong", d=D, heads=2, ff=32, delta=True))
    b = frames("pong", 6)  # rows 0..5, treated as consecutive steps for the shapes only
    train = {"grid": b["grid"], "next_grid": b["next_grid"], "action": b["action"]}
    starts = torch.tensor([0, 1, 2])
    one = rollout_loss(enc, pred, train, starts, 1, 4, "mse", "cpu")
    assert torch.isfinite(one)
    loss = rollout_loss(enc, pred, train, starts, 3, 4, "mse", "cpu")
    loss.backward()
    assert pred.out.weight.grad.abs().sum() > 0  # the predictor learns from its own rollouts


def test_pred_pos_flag():
    """--pred-pos adds one (T, d) table to the predictor; without it, the state dict matches the
    checkpoints saved before Exp 15, so they still load."""
    import dataclasses

    from tinyworldformer.games import get
    from tinyworldformer.jepa.train import Config, build

    c = Config("pong", d=16, heads=2, ff=32, enc_layers=1, pred_layers=1)
    _, p_old = build(c)
    _, p_new = build(dataclasses.replace(c, pred_pos=True))
    assert "pos" not in p_old.state_dict()
    assert p_new.pos.shape == (get("pong").T, 16)
    assert set(p_new.state_dict()) - set(p_old.state_dict()) == {"pos"}
    z, a = torch.randn(3, get("pong").T, 16), torch.zeros(3, dtype=torch.long)
    assert p_new(z, a).shape == z.shape


def test_pred_center_flag():
    """--pred-center: the blocks see tokens with the frame's mean removed, so adding the same
    vector to every token of z changes nothing but the delta path's copy of z. Off: no change."""
    import dataclasses

    from tinyworldformer.games import get
    from tinyworldformer.jepa.train import Config, build

    torch.manual_seed(0)
    T = get("pong").T
    c = Config("pong", d=16, heads=2, ff=32, enc_layers=1, pred_layers=1, delta=True, pred_center=True)
    _, p = build(c)
    torch.nn.init.normal_(p.out.weight)  # leave the zero init so the blocks matter
    z, a = torch.randn(3, T, 16), torch.zeros(3, dtype=torch.long)
    shift = torch.randn(3, 1, 16)
    with torch.no_grad():
        # centered input is blind to a shift shared by all tokens; the output moves by exactly that shift
        assert torch.allclose(p(z + shift, a), p(z, a) + shift, atol=1e-5)
        _, p_off = build(dataclasses.replace(c, pred_center=False))
        p_off.load_state_dict(p.state_dict())  # same parameters: the flag adds none
        torch.nn.init.normal_(p_off.out.weight)
        assert not torch.allclose(p_off(z + shift, a), p_off(z, a) + shift, atol=1e-3)


def test_capture_attention_collects_predictor_maps_and_restores_softmax():
    from tinyworldformer.jepa.rollout import capture_attention
    from tinyworldformer.rustexport import qat

    torch.manual_seed(0)
    enc, pred = build(Config("pong", d=D, heads=2, ff=32, pred_layers=3))
    b = frames("pong", 4)
    orig = qat.softmax_u8
    with torch.no_grad():
        z = enc(b["grid"])  # outside: the encoder's blocks would be captured too
        with capture_attention() as maps:
            pred(z, b["action"])
    T = games.get("pong").T
    assert len(maps) == 3 and maps[0].shape == (4, 2, T, T)
    assert torch.allclose(maps[0].sum(-1), torch.ones(4, 2, T), atol=1e-5)  # rows are distributions
    assert qat.softmax_u8 is orig
    with pytest.raises(RuntimeError), capture_attention():
        raise RuntimeError
    assert qat.softmax_u8 is orig  # restored even after an error


def test_crossings_breakdown():
    from types import SimpleNamespace

    from tinyworldformer.jepa.rollout import crossings

    torch.manual_seed(0)
    enc, pred = build(Config("pong", d=D, heads=2, ff=32, pred_layers=2))
    enc.eval(), pred.eval()
    b = frames("pong", 64)
    y0, ok0 = probes.targets("pong", b["grid"].numpy())
    y1, ok1 = probes.targets("pong", b["next_grid"].numpy())
    ok = torch.from_numpy(ok0 & ok1)
    w = SimpleNamespace(n=int(ok.sum()), frames={0: b["grid"][ok], 1: b["next_grid"][ok]},
                        actions=b["action"][ok][:, None],
                        y={0: {k: torch.from_numpy(v)[ok] for k, v in y0.items()},
                           1: {k: torch.from_numpy(v)[ok] for k, v in y1.items()}})
    with torch.no_grad():
        probe = probes.LinearProbes(probes.fields("pong")).fit(enc(w.frames[0]).flatten(1), w.y[0], steps=5)
    c = crossings(enc, pred, w, probe, "pong")
    assert abs(sum(k["share"] for k in c["kinds"].values()) - 1) < 1e-6
    if c["n_cross"]:
        assert len(c["attn"]) == 2 and all(0 <= a["best"] <= 1 for a in c["attn"])
    assert crossings(enc, pred, w, probe, "flappy") is None  # no CROSSING entry: skipped


def test_local_attention_predictor():
    """--pred-local: a 3x3 patch neighbourhood mask. Without the mask the block is exactly a
    LoopedBlock; with it, attention outside the neighbourhood is zero; no new saved parameters."""
    import dataclasses

    from tinyworldformer.jepa.predictor import LocalBlock, local_mask
    from tinyworldformer.jepa.rollout import capture_attention
    from tinyworldformer.rustexport.qat import LoopedBlock

    g = games.get("pong")
    m = local_mask(g.GH, g.GW)
    near = (m == 0).sum(1)
    assert near[0] == 4 and near[g.GW + 1] == 9  # a corner patch sees 4 (itself included), an inner one 9
    assert torch.equal(m, m.T)

    torch.manual_seed(0)
    plain = LoopedBlock(D, 2, 32, loops=1)
    local = LocalBlock(D, 2, 32, torch.zeros(g.T, g.T))
    local.load_state_dict(plain.state_dict())  # same parameters, the buffer isn't saved
    x = torch.randn(3, g.T, D)
    with torch.no_grad():
        assert torch.allclose(local(x, 0), plain(x, 0), atol=1e-6)

    c = Config("pong", d=D, heads=2, ff=32, pred_layers=2)
    _, p_plain = build(c)
    _, p_local = build(dataclasses.replace(c, pred_local=True))
    assert set(p_local.state_dict()) == set(p_plain.state_dict())
    with torch.no_grad(), capture_attention() as maps:
        p_local(torch.randn(3, g.T, D), torch.zeros(3, dtype=torch.long))
    assert len(maps) == 2 and (maps[0][:, :, ~(m == 0)] == 0).all()  # nothing leaks outside 3x3


def test_local_predictor_is_per_patch():
    """Changing one patch's latent changes only that patch's prediction: no patch sees another."""
    from tinyworldformer.jepa.local import LocalPredictor
    torch.manual_seed(0)
    m = LocalPredictor(3, 8, 16)
    torch.nn.init.normal_(m.net[-1].weight)  # undo the zero init so the output depends on the input
    z, a = torch.randn(2, 5, 8), torch.tensor([0, 2])
    out = m(z, a)
    z2 = z.clone(); z2[:, 3] += 1.0
    diff = (m(z2, a) - out).abs().sum(-1)  # (B, T)
    assert diff[:, 3].min() > 0 and diff[:, [0, 1, 2, 4]].max() == 0


def test_local_weight_and_weighted_loss():
    from tinyworldformer.jepa.local import LocalPredictor, local_weight
    from tinyworldformer.jepa.losses import prediction_loss
    m = LocalPredictor(3, 8, 16)  # zero init: predicts copy, so its error is |target - z|^2
    z, a = torch.zeros(2, 4, 8), torch.tensor([0, 1])
    target = z.clone(); target[0, 2] = 1.0  # one patch changes
    w = local_weight(m, z, a, target, k=1.0)
    assert w.shape == (2, 4) and w[0, 2] > w[0, 0] == 1.0
    pred = torch.randn(2, 4, 8)
    assert torch.allclose(prediction_loss(pred, target, weight=torch.ones(2, 4)), prediction_loss(pred, target))
