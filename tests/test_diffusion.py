"""Checks of the diffusion process against its definitions, with oracle denoisers in place of the network, and of
the guidance, the social module, the derived features and the rebuilt ball.

Usage: python -m tests.test_diffusion (or pytest tests)
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from datatools.config import KINEMATICS, N_AGENTS, TEAM_SIZE
from datatools.dataset import (
    BALL_DRAG,
    BALL_LEAD,
    BALL_RADIUS,
    derive_kinematics,
    held_out,
    heuristic_possessor,
    observation_mask,
    possessor_sequence,
    reconstruct_ball,
)
from datatools.metrics import compute_ball, possessor_accuracy
from models.denoiser import CrossGuid, JointDenoiser
from models.diffusion import DISC_SCHEDULES, JointDiffusion, StepSampler, guidance_of
from models.social import SocialAttention
from train import update_ema

SEQ_LEN = 40


class OracleDenoiser(nn.Module):
    """Returns the exact noise of the noisy positions it is given and the clean possessor with certainty."""

    def __init__(self, diffusion_args: dict, xy: torch.Tensor, poss: torch.Tensor):
        super().__init__()
        self.alpha_bar = JointDiffusion(nn.Identity(), **diffusion_args).alpha_bar
        self.xy, self.poss = xy, poss

    def forward(self, x: torch.Tensor, step: torch.Tensor, guide=None):
        alpha_bar = self.alpha_bar[step][:, None, None, None]
        noise = (x[..., :2] - alpha_bar.sqrt() * self.xy) / (1 - alpha_bar).sqrt()
        return noise, F.one_hot(self.poss, N_AGENTS).float() * 100


class GuideRecorder(nn.Module):
    """Keeps the guide it is called with."""

    def forward(self, x: torch.Tensor, step: torch.Tensor, guide=None):
        self.guide = guide
        return torch.zeros(*x.shape[:3], 2), torch.zeros(x.shape[:3])


def random_scenes(n: int):
    xy = torch.rand(n, SEQ_LEN, N_AGENTS, 2) * 2 - 1
    poss = torch.randint(0, N_AGENTS, (n, SEQ_LEN))
    return xy, poss, observation_mask("future", SEQ_LEN).expand(n, -1)


def test_schedules():
    for schedule in DISC_SCHEDULES:
        diffusion = JointDiffusion(nn.Identity(), disc_schedule=schedule)
        assert diffusion.alpha_bar[0] == 1 and diffusion.disc_alpha_bar[0] == 1
        assert (diffusion.alpha_bar.diff() < 0).all() and (diffusion.disc_alpha_bar.diff() < 0).all()
        assert diffusion.disc_step.tolist()[:7] == [0, 1, 1, 1, 1, 1, 2] and diffusion.disc_step[-1] == 10
    resample = JointDiffusion(nn.Identity(), disc_schedule="resample")
    assert torch.equal(resample.disc_alpha_bar, resample.alpha_bar[::5])
    assert resample.disc_alpha_bar[-1] < 1e-4  # the possessor is uniform at the last step


def test_q_sample_marginals():
    torch.manual_seed(0)
    diffusion = JointDiffusion(nn.Identity())
    xy, poss, _ = random_scenes(2000)
    for s in (3, 20, 35, 50):
        step = torch.full((len(xy),), s)
        noisy_xy, noisy_poss, noise = diffusion.q_sample(xy, poss, step)
        alpha_bar = diffusion.alpha_bar[s]
        assert torch.allclose(noisy_xy, alpha_bar.sqrt() * xy + (1 - alpha_bar).sqrt() * noise, atol=1e-5)
        disc_alpha_bar = diffusion.disc_alpha_bar[diffusion.disc_step[s]]
        kept = (noisy_poss == poss).float().mean()
        assert abs(kept - (disc_alpha_bar + (1 - disc_alpha_bar) / N_AGENTS)) < 0.01, (s, kept)


def test_posterior_matches_bayes():
    """The closed form equals q(E_k | E_k_prev) q(E_k_prev | E_0) normalised over E_k_prev (single and double steps)."""
    diffusion = JointDiffusion(nn.Identity(), disc_schedule="quad")
    uniform = torch.full((N_AGENTS, N_AGENTS), 1 / N_AGENTS)
    for k, k_prev in ((10, 9), (4, 3), (2, 1), (1, 0), (8, 6)):
        alpha = diffusion.disc_alpha_bar[k] / diffusion.disc_alpha_bar[k_prev]
        forward = alpha * torch.eye(N_AGENTS) + (1 - alpha) * uniform  # [E_k_prev, E_k]
        alpha_bar_prev = diffusion.disc_alpha_bar[k_prev]
        marginal = alpha_bar_prev * torch.eye(N_AGENTS) + (1 - alpha_bar_prev) * uniform  # [E_0, E_k_prev]
        for clean, noisy in ((0, 0), (3, 7), (22, 5)):
            bayes = forward[:, noisy] * marginal[clean]
            probs = F.one_hot(torch.tensor([[clean]]), N_AGENTS).float()
            post = diffusion.poss_posterior(torch.tensor([[noisy]]), probs, torch.tensor([k]), torch.tensor([k_prev]))
            assert torch.allclose(post[0, 0], bayes / bayes.sum(), atol=1e-6), (k, k_prev, clean, noisy)
            assert abs(post.sum() - 1) < 1e-5


def test_losses_vanish_for_the_oracle():
    torch.manual_seed(0)
    xy, poss, obs_mask = random_scenes(64)
    diffusion = JointDiffusion(OracleDenoiser({}, xy, poss))
    for s in (1, 5, 6, 30, 50):
        losses = diffusion(xy, poss, obs_mask, torch.full((len(xy),), s))
        assert losses["xy_loss"].max() < 1e-4 and losses["poss_loss"].abs().max() < 1e-4, (s, losses)


def test_possessor_loss_is_positive_for_a_wrong_prediction():
    torch.manual_seed(0)
    xy, poss, obs_mask = random_scenes(64)
    diffusion = JointDiffusion(OracleDenoiser({}, xy, (poss + 1) % N_AGENTS))
    for s in (1, 30, 50):
        poss_loss = diffusion(xy, poss, obs_mask, torch.full((len(xy),), s))["poss_loss"]
        assert poss_loss.min() > 0, (s, poss_loss.min())


def test_sampling_with_the_oracle_recovers_the_scene():
    torch.manual_seed(0)
    xy, poss, obs_mask = random_scenes(8)
    for schedule in DISC_SCHEDULES:
        for skip in (5, 10, 1):
            diffusion = JointDiffusion(OracleDenoiser({"disc_schedule": schedule}, xy, poss), disc_schedule=schedule)
            pred_xy, pred_poss = diffusion.sample(xy, poss, obs_mask, skip=skip)
            assert torch.allclose(pred_xy, xy, atol=1e-2), (schedule, skip, (pred_xy - xy).abs().max())
            assert torch.equal(pred_poss, poss)


def test_sampling_keeps_the_observed_frames():
    torch.manual_seed(0)
    xy, poss, _ = random_scenes(4)
    for task in ("future", "imputation"):
        obs_mask = observation_mask(task, SEQ_LEN).expand(len(xy), -1)
        for lambda_e in (0.1, 0.0):
            diffusion = JointDiffusion(JointDenoiser(model_dim=32, n_heads=4), lambda_e=lambda_e)
            pred_xy, pred_poss = diffusion.sample(xy, poss, obs_mask)
            assert torch.equal(pred_xy[obs_mask], xy[obs_mask]) and torch.equal(pred_poss[obs_mask], poss[obs_mask])
            assert torch.isfinite(pred_xy).all() and not torch.equal(pred_xy[~obs_mask], xy[~obs_mask])
            losses = diffusion(xy, poss, obs_mask, torch.randint(1, 51, (len(xy),)))
            assert all(v.shape == (len(xy),) and torch.isfinite(v).all() for v in losses.values())
            assert torch.allclose(losses["loss"], losses["xy_loss"] + lambda_e * losses["poss_loss"])
            assert (losses["poss_loss"] > 0).all() == (lambda_e > 0)


def test_without_joint_the_possessor_is_not_read():
    torch.manual_seed(0)
    xy, poss, obs_mask = random_scenes(4)
    diffusion = JointDiffusion(JointDenoiser(model_dim=32, n_heads=4), lambda_e=0.0)
    step = torch.full((len(xy),), 20)
    out = diffusion.denoise(xy, poss, xy, poss, obs_mask, step)[0]
    other = diffusion.denoise(xy, (poss + 1) % N_AGENTS, xy, (poss + 3) % N_AGENTS, obs_mask, step)[0]
    assert torch.equal(out, other)


def test_kinematics_are_read_on_the_observed_frames_only():
    torch.manual_seed(0)
    xy, poss, obs_mask = random_scenes(4)
    feats = torch.cat([xy, torch.randn(*xy.shape[:3], len(KINEMATICS) - 2)], -1)
    diffusion = JointDiffusion(JointDenoiser(model_dim=32, n_heads=4, feat_dim=len(KINEMATICS)))
    step = torch.full((len(xy),), 20)
    out = diffusion.denoise(xy, poss, feats, poss, obs_mask, step)[0]

    changed = feats.clone()
    changed[:, 10:] += 1  # the unobserved frames, positions included
    assert torch.equal(diffusion.denoise(xy, poss, changed, poss, obs_mask, step)[0], out)
    changed = feats.clone()
    changed[:, :10, :, 2:] += 1  # the kinematics of the observed frames
    assert not torch.equal(diffusion.denoise(xy, poss, changed, poss, obs_mask, step)[0], out)

    pred_xy, pred_poss = diffusion.sample(feats, poss, obs_mask)
    assert pred_xy.shape == xy.shape and torch.equal(pred_xy[obs_mask], xy[obs_mask])
    assert all(torch.isfinite(v).all() for v in diffusion(feats, poss, obs_mask, step).values())


def test_denoiser_shapes():
    for guidance, max_params in ((None, 6.0e6), ("wpg", 6.6e6), ("action", 6.6e6)):
        denoiser = JointDenoiser(guidance=guidance, team_split=True, inducing=True)  # the model of the trials so far
        n_params = sum(p.numel() for p in denoiser.parameters())
        for seq_len in (SEQ_LEN, 50):
            guide = torch.randint(0, N_AGENTS, (2, 2 if guidance == "action" else seq_len))
            noise, logits = denoiser(torch.randn(2, seq_len, N_AGENTS, 7), torch.tensor([1, 50]), guide)
            assert noise.shape == (2, seq_len, N_AGENTS, 2) and logits.shape == (2, seq_len, N_AGENTS)
        assert 5.0e6 < n_params < max_params, n_params


def test_social_attention_is_equivariant_within_its_sets():
    model_dim = 32
    x = torch.randn(3, N_AGENTS, model_dim)
    teams = [1 + k * TEAM_SIZE + torch.randperm(TEAM_SIZE) for k in range(2)]
    within = torch.cat([torch.zeros(1, dtype=torch.long), *teams])  # a new order inside each team
    across = torch.roll(torch.arange(N_AGENTS), 1)  # every slot shifted: the ball and both teams mixed
    for team_split in (True, False):
        for inducing in (True, False):
            social = SocialAttention(model_dim, 64, team_split, inducing)
            out = social(x)
            assert out.shape == x.shape
            assert torch.allclose(social(x[:, within]), out[:, within], atol=1e-4)
            assert torch.allclose(social(x[:, across]), out[:, across], atol=1e-4) != team_split

            # the options reach the blocks of the denoiser
            denoiser = JointDenoiser(model_dim, 4, social_dim=64, team_split=team_split, inducing=inducing)
            names = [name for name, _ in denoiser.named_parameters()]
            assert any("team_encs" in name for name in names) == team_split
            assert any("inducing_points" in name for name in names) == inducing
            assert denoiser.blocks[0].social.fpe_enc.predictor.in_features == 64
            noise, logits = denoiser(torch.randn(2, 5, N_AGENTS, 7), torch.tensor([1, 50]))
            assert noise.shape == (2, 5, N_AGENTS, 2) and logits.shape == (2, 5, N_AGENTS)


def test_possessor_sequence():
    poss = torch.tensor(
        [
            [1, 1, 1, 1, 0, 0, 0, 0, 3, 3, 3],  # the example of the paper
            [0, 5, 0, 5, 5, 7, 0, 5, 0, 0, 22],  # a player keeps one entry over a gap, and returns after another
            [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        ]
    )
    guide = possessor_sequence(poss)
    assert guide.shape == poss.shape
    assert guide[0].tolist() == [1, 3] + [0] * 9
    assert guide[1].tolist() == [5, 7, 5, 22] + [0] * 7
    assert guide[2].tolist() == [0] * 11


def test_cross_guid_updates_the_ball_from_the_guide():
    torch.manual_seed(0)
    cross_guid = CrossGuid(model_dim=32, n_heads=4)
    h = torch.randn(3, N_AGENTS, SEQ_LEN, 32)
    guide = possessor_sequence(torch.randint(0, N_AGENTS, (3, SEQ_LEN)))
    out, other = cross_guid(h, guide), cross_guid(h, torch.zeros_like(guide))
    assert out.shape == h.shape
    assert not torch.allclose(out[:, 0], other[:, 0]) and torch.equal(out[:, 1:], other[:, 1:])
    added = cross_guid.agent_embed.weight[1:, None, :].expand_as(h[:, 1:])
    assert torch.allclose(out[:, 1:] - h[:, 1:], added, atol=1e-5)

    # entries after the sequence are the empty one whatever the length of the guide
    longer = torch.cat([guide, torch.zeros_like(guide)], dim=1)
    assert not torch.allclose(cross_guid(h, longer)[:, 0], out[:, 0])  # the ball sees how many entries are empty


def test_cross_guid_updates_every_agent_from_an_action():
    torch.manual_seed(0)
    cross_guid = CrossGuid(model_dim=32, n_heads=4, all_agents=True)
    h = torch.randn(3, N_AGENTS, SEQ_LEN, 32)
    guide = torch.tensor([[3, 7], [3, 3], [15, 20]])  # a pass, a dribble, a pass of the other team
    out, none = cross_guid(h, guide), cross_guid(h, torch.zeros_like(guide))
    assert out.shape == h.shape
    assert ((out - none).abs().amax(dim=(2, 3)) > 1e-4).all()  # every agent of every scene reads the guide
    swapped = cross_guid(h, guide.flip(1))
    assert not torch.allclose(swapped[0], out[0]) and torch.allclose(swapped[1], out[1])  # actor and target differ


def test_guidance_of_a_run():
    assert guidance_of({"wpg": False}) is None  # runs from before --action
    assert guidance_of({"wpg": True, "action": False}) == "wpg"
    assert guidance_of({"wpg": False, "action": True}) == "action"
    try:
        JointDenoiser(guidance="text")
    except ValueError:
        pass
    else:
        raise AssertionError("an unknown guidance must be refused")


def test_guide_is_read_by_a_guided_model_only():
    torch.manual_seed(0)
    xy, poss, obs_mask = random_scenes(4)
    step = torch.full((len(xy),), 20)
    for guidance in ("wpg", "action", None):
        guide = torch.randint(1, N_AGENTS, (len(xy), 2)) if guidance == "action" else possessor_sequence(poss)
        diffusion = JointDiffusion(JointDenoiser(model_dim=32, n_heads=4, guidance=guidance))
        out = diffusion.denoise(xy, poss, xy, poss, obs_mask, step, guide)[0]
        other = diffusion.denoise(xy, poss, xy, poss, obs_mask, step, torch.zeros_like(guide))[0]
        assert torch.equal(out, other) == (guidance is None)
        pred_xy, pred_poss = diffusion.sample(xy, poss, obs_mask, guide)
        assert pred_xy.shape == xy.shape and torch.isfinite(pred_xy).all() and pred_poss.shape == poss.shape


def test_guide_is_dropped_in_training_only():
    torch.manual_seed(0)
    xy, poss, obs_mask = random_scenes(2000)
    guide = torch.randint(1, N_AGENTS, poss.shape)
    step = torch.randint(1, 51, (len(xy),))

    recorder = GuideRecorder()
    JointDiffusion(recorder, guide_drop=0.25)(xy, poss, obs_mask, step, guide)
    dropped = (recorder.guide == 0).all(dim=1)
    assert abs(dropped.float().mean() - 0.25) < 0.03, dropped.float().mean()
    assert torch.equal(recorder.guide[~dropped], guide[~dropped])  # a guide is emptied whole or kept whole

    JointDiffusion(recorder)(xy, poss, obs_mask, step, guide)
    assert torch.equal(recorder.guide, guide)
    JointDiffusion(recorder, guide_drop=0.25).sample(xy[:4], poss[:4], obs_mask[:4], guide[:4])
    assert torch.equal(recorder.guide, guide[:4])


def test_derived_kinematics_read_no_later_frame():
    rng = np.random.default_rng(0)
    xy, fps = rng.normal(size=(3, SEQ_LEN, N_AGENTS, 2)), 6.25
    feats = derive_kinematics(xy, fps)
    assert feats.shape == (3, SEQ_LEN, N_AGENTS, len(KINEMATICS)) and np.array_equal(feats[..., :2], xy)

    vel = (xy[:, 9] - xy[:, 8]) * fps
    assert np.allclose(feats[:, 9, :, 2:4], vel) and np.allclose(feats[:, 9, :, 4], np.linalg.norm(vel, axis=-1))
    accel = np.linalg.norm(vel - (xy[:, 8] - xy[:, 7]) * fps, axis=-1) * fps
    assert np.allclose(feats[:, 9, :, 5], accel)
    assert np.array_equal(feats[:, 0, :, 2:5], feats[:, 1, :, 2:5]) and (feats[:, :2, :, 5] == 0).all()

    changed = xy.copy()
    changed[:, 10:] += 1  # the frames after the tenth
    assert np.array_equal(derive_kinematics(changed, fps)[:, :10], feats[:, :10])


def test_held_out_scenes_are_the_same_at_every_call():
    held = held_out(2093, 0.1)
    assert held.sum() == 209 and (held == held_out(2093, 0.1)).all()
    assert 0 < held[:1000].sum() < 209  # drawn across the scenes, not a block of them
    assert not held_out(2093, 0.0).any()


def test_step_sampler():
    torch.manual_seed(0)
    sampler = StepSampler(50)
    assert abs(sampler.probs() - 1 / 50).max() < 1e-12  # uniform before every step has a full history
    for _ in range(StepSampler.HISTORY):
        step = torch.arange(1, 51)
        sampler.update(step, torch.where(step == 50, 9.0, 1.0))
    probs = sampler.probs()
    assert abs(probs.sum() - 1) < 1e-9 and probs[49] > 8 * probs[0] and abs(probs[0] - probs[48]) < 1e-12
    step, weights = sampler.sample(4000, torch.device("cpu"))
    assert step.min() >= 1 and step.max() <= 50
    assert torch.allclose(weights, torch.as_tensor(1 / (50 * probs[step.numpy() - 1]), dtype=torch.float32))
    assert abs(weights.mean() - 1) < 0.1  # the weights undo the sampling bias on average


def test_ema_moves_towards_the_model():
    torch.manual_seed(0)
    model, ema_model = nn.Linear(3, 2), nn.Linear(3, 2)
    weight = model.weight.detach().clone()
    gap = ema_model.weight.detach() - weight
    update_ema(ema_model, model, 0.999, 1)  # the first updates decay faster: by 2 / 11 here, not 0.999
    assert torch.allclose(ema_model.weight - weight, gap * 2 / 11, atol=1e-6)
    update_ema(ema_model, model, 0.999, 10**6)
    assert torch.allclose(ema_model.weight - weight, gap * 2 / 11 * 0.999, atol=1e-6)
    assert torch.equal(model.weight, weight)


def test_ball_realism():
    ball = torch.tensor([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [2.0, 1.0], [2.0, 2.0]])  # turns by 90 degrees at frame 2
    near, far = torch.tensor([2.0, 3.0]).expand(5, 2), torch.tensor([40.0, 0.0]).expand(5, 2)
    xy = torch.stack([ball, near, far], dim=1)[None, None]  # (1, 1, T, N, 2)
    obs_mask = torch.tensor([[True, False, False, False, False]])
    out = compute_ball(xy, heuristic_possessor(xy), obs_mask)
    turn = torch.tanh(torch.tensor(torch.pi / 2)) * 3  # the nearest player is 3 m away at the turn
    assert torch.allclose(out["real_loss_avg"], turn / 3)  # of the frames 1 to 3, the last one having no turn
    assert torch.allclose(out["free_ball_avg"], torch.tensor(0.75))  # a possessor at the last frame only
    still = xy.clone()
    still[..., 0, :] = 0.0
    assert compute_ball(still, heuristic_possessor(still), obs_mask)["real_loss_avg"].item() == 0  # no turn at rest


def ball_scene(ball: list, poss: list) -> tuple:
    """A scene (T, 3, 2) at 5 fps of the given ball track, a player running along x at 5 m/s from the centre and
    one standing at (20, 0), with the possessors (T,)."""
    n_frames = len(poss)
    runner = np.stack([np.arange(n_frames), np.zeros(n_frames)], axis=1)
    stander = np.tile([20.0, 0.0], (n_frames, 1))
    return np.stack([np.array(ball, dtype=float), runner, stander], axis=1), np.array(poss)


def off_line(points: np.ndarray, start: np.ndarray, end: np.ndarray) -> np.ndarray:
    """Distances (n,) of points (n, 2) from the line through start and end."""
    along = (end - start) / np.linalg.norm(end - start)
    return np.abs((points - start) @ np.array([-along[1], along[0]]))


def test_reconstructed_ball_is_held_and_passed():
    wild = [[0, 0], [1, 3], [5, -4], [9, 6], [12, 1], [14, 9], [20, 3], [20, 0]]
    xy, poss = ball_scene(wild, [1, 1, 1, 0, 0, 0, 0, 2])
    new_xy, new_poss = reconstruct_ball(xy, poss, fps=5.0)
    ball = new_xy[:, 0]
    assert np.array_equal(new_xy[:, 1:], xy[:, 1:]) and np.array_equal(new_poss, poss)
    assert np.allclose(ball[:3], xy[:3, 1] + [BALL_LEAD, 0])  # ahead of the player that runs with it
    assert np.allclose(ball[7], xy[7, 2])  # at the feet of the one that stands
    steps = np.diff(ball[2:], axis=0)  # of the pass, from the frame it is let go to the one it is got
    assert np.allclose(steps[:, 1], 0) and (np.diff(steps[:, 0]) < 0).all()  # straight and slowing down
    dist = ball[7, 0] - ball[2, 0]
    v_start, v_end = np.expm1(BALL_DRAG * dist) / BALL_DRAG, -np.expm1(-BALL_DRAG * dist) / BALL_DRAG
    assert v_end < steps[-1, 0] * 5 < steps[0, 0] * 5 < v_start  # speeds per pass time of the drag at its ends

    batch_xy, batch_poss = reconstruct_ball(np.stack([xy, xy])[None], np.stack([poss, poss])[None], fps=5.0)
    assert batch_xy.shape == (1, 2, 8, 3, 2) and np.array_equal(batch_xy[0, 1], new_xy)
    assert np.array_equal(batch_poss[0, 0], new_poss)


def test_reconstructed_ball_fills_a_gap_of_one_possessor():
    xy, poss = ball_scene([[0, 0], [1, 0], [9, 9], [9, 9], [4, 0], [5, 0]], [1, 1, 0, 0, 1, 1])
    new_xy, new_poss = reconstruct_ball(xy, poss, fps=5.0)
    assert (new_poss == 1).all() and np.allclose(new_xy[:, 0], xy[:, 1] + [BALL_LEAD, 0])


def test_reconstructed_ball_leaves_the_pitch():
    track = [[45, 0], [46, 0], [49, 2], [51, 1], [54, 0], [50, 0], [50, 0], [50, 0]]  # over the goal line, then back
    xy, poss = ball_scene(track, [2, 2, 0, 0, 0, 0, 1, 1])
    xy[:, 2] = [46.0, 0.0]
    new_xy, new_poss = reconstruct_ball(xy, poss, fps=5.0)
    ball = new_xy[:, 0]
    assert np.array_equal(new_poss, [2, 2, 0, 0, 0, 0, 0, 0])  # nobody has it once it is out
    line_x = 52.5 + BALL_RADIUS  # the whole ball is over the goal line between the frames 3 and 4
    crossing = np.array([line_x, 1 - (line_x - 51) / 3])
    assert np.allclose(ball[1], [46, 0]) and np.allclose(off_line(ball[2:], ball[1], crossing), 0)
    assert ball[3, 0] < line_x < ball[4, 0] and (np.diff(ball[1:, 0], n=2) < 0).all()  # rolling on, ever slower

    xy, poss = ball_scene([[40, 0], [40, 0], [43, 1], [46, 2], [48, 3]], [2, 2, 0, 0, 0])  # stays in the pitch
    xy[:, 2] = [40.0, 0.0]
    new_xy, new_poss = reconstruct_ball(xy, poss, fps=5.0)
    assert np.array_equal(new_poss, poss) and np.allclose(new_xy[-1, 0], [48, 3])  # to where the given ball ends
    assert np.allclose(off_line(new_xy[2:4, 0], new_xy[1, 0], new_xy[-1, 0]), 0)


def test_reconstructed_ball_free_at_the_first_frame_goes_on_from_there():
    wild = [[0, 0], [3, 2], [6, -1], [9, 3], [14, -2], [20, 0]]
    xy, poss = ball_scene(wild, [0, 0, 0, 0, 0, 2])
    new_xy, new_poss = reconstruct_ball(xy, poss, fps=5.0)
    assert np.array_equal(new_poss, poss) and np.allclose(new_xy[0, 0], xy[0, 0])
    assert np.allclose(off_line(new_xy[1:5, 0], xy[0, 0], xy[5, 2]), 0) and np.allclose(new_xy[5, 0], xy[5, 2])


def test_possessor_accuracy_reads_the_unobserved_frames():
    pred = torch.tensor([[[1, 2, 2, 0], [1, 0, 0, 0]]])
    acc = possessor_accuracy(pred, torch.tensor([[5, 2, 2, 2]]), torch.tensor([[True, False, False, False]]))
    assert torch.allclose(acc, torch.tensor([[2 / 3, 0.0]]))


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print(f"ok  {name}")
