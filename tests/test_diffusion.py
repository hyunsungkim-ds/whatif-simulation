"""Checks of the diffusion process against its definitions, with oracle denoisers in place of the network.

Usage: python -m tests.test_diffusion (or pytest tests)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from datatools.config import KINEMATICS, N_AGENTS
from datatools.dataset import observation_mask
from models.denoiser import JointDenoiser
from models.diffusion import DISC_SCHEDULES, JointDiffusion, StepSampler

SEQ_LEN = 40


class OracleDenoiser(nn.Module):
    """Returns the exact noise of the noisy positions it is given and the clean possessor with certainty."""

    def __init__(self, diffusion_args: dict, pos: torch.Tensor, poss: torch.Tensor):
        super().__init__()
        self.alpha_bar = JointDiffusion(nn.Identity(), **diffusion_args).alpha_bar
        self.pos, self.poss = pos, poss

    def forward(self, x: torch.Tensor, step: torch.Tensor):
        alpha_bar = self.alpha_bar[step][:, None, None, None]
        noise = (x[..., :2] - alpha_bar.sqrt() * self.pos) / (1 - alpha_bar).sqrt()
        return noise, F.one_hot(self.poss, N_AGENTS).float() * 100


def random_scenes(n: int):
    pos = torch.rand(n, SEQ_LEN, N_AGENTS, 2) * 2 - 1
    poss = torch.randint(0, N_AGENTS, (n, SEQ_LEN))
    return pos, poss, observation_mask("future", SEQ_LEN).expand(n, -1)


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
    pos, poss, _ = random_scenes(2000)
    for s in (3, 20, 35, 50):
        step = torch.full((len(pos),), s)
        noisy_pos, noisy_poss, noise = diffusion.q_sample(pos, poss, step)
        alpha_bar = diffusion.alpha_bar[s]
        assert torch.allclose(noisy_pos, alpha_bar.sqrt() * pos + (1 - alpha_bar).sqrt() * noise, atol=1e-5)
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
    pos, poss, obs_mask = random_scenes(64)
    diffusion = JointDiffusion(OracleDenoiser({}, pos, poss))
    for s in (1, 5, 6, 30, 50):
        losses = diffusion(pos, poss, obs_mask, torch.full((len(pos),), s))
        assert losses["pos_loss"].max() < 1e-4 and losses["poss_loss"].abs().max() < 1e-4, (s, losses)


def test_possessor_loss_is_positive_for_a_wrong_prediction():
    torch.manual_seed(0)
    pos, poss, obs_mask = random_scenes(64)
    diffusion = JointDiffusion(OracleDenoiser({}, pos, (poss + 1) % N_AGENTS))
    for s in (1, 30, 50):
        poss_loss = diffusion(pos, poss, obs_mask, torch.full((len(pos),), s))["poss_loss"]
        assert poss_loss.min() > 0, (s, poss_loss.min())


def test_sampling_with_the_oracle_recovers_the_scene():
    torch.manual_seed(0)
    pos, poss, obs_mask = random_scenes(8)
    for schedule in DISC_SCHEDULES:
        for skip in (5, 10, 1):
            diffusion = JointDiffusion(OracleDenoiser({"disc_schedule": schedule}, pos, poss), disc_schedule=schedule)
            pred_pos, pred_poss = diffusion.sample(pos, poss, obs_mask, skip=skip)
            assert torch.allclose(pred_pos, pos, atol=1e-2), (schedule, skip, (pred_pos - pos).abs().max())
            assert torch.equal(pred_poss, poss)


def test_sampling_keeps_the_observed_frames():
    torch.manual_seed(0)
    pos, poss, _ = random_scenes(4)
    for task in ("future", "imputation"):
        obs_mask = observation_mask(task, SEQ_LEN).expand(len(pos), -1)
        for lambda_e in (0.1, 0.0):
            diffusion = JointDiffusion(JointDenoiser(dim=32, n_heads=4), lambda_e=lambda_e)
            pred_pos, pred_poss = diffusion.sample(pos, poss, obs_mask)
            assert torch.equal(pred_pos[obs_mask], pos[obs_mask]) and torch.equal(pred_poss[obs_mask], poss[obs_mask])
            assert torch.isfinite(pred_pos).all() and not torch.equal(pred_pos[~obs_mask], pos[~obs_mask])
            losses = diffusion(pos, poss, obs_mask, torch.randint(1, 51, (len(pos),)))
            assert all(v.shape == (len(pos),) and torch.isfinite(v).all() for v in losses.values())
            assert torch.allclose(losses["loss"], losses["pos_loss"] + lambda_e * losses["poss_loss"])
            assert (losses["poss_loss"] > 0).all() == (lambda_e > 0)


def test_without_joint_the_possessor_is_not_read():
    torch.manual_seed(0)
    pos, poss, obs_mask = random_scenes(4)
    diffusion = JointDiffusion(JointDenoiser(dim=32, n_heads=4), lambda_e=0.0)
    step = torch.full((len(pos),), 20)
    out = diffusion.denoise(pos, poss, pos, poss, obs_mask, step)[0]
    other = diffusion.denoise(pos, (poss + 1) % N_AGENTS, pos, (poss + 3) % N_AGENTS, obs_mask, step)[0]
    assert torch.equal(out, other)


def test_kinematics_are_read_on_the_observed_frames_only():
    torch.manual_seed(0)
    pos, poss, obs_mask = random_scenes(4)
    feats = torch.cat([pos, torch.randn(*pos.shape[:3], len(KINEMATICS) - 2)], -1)
    diffusion = JointDiffusion(JointDenoiser(dim=32, n_heads=4, feat_dim=len(KINEMATICS)))
    step = torch.full((len(pos),), 20)
    out = diffusion.denoise(pos, poss, feats, poss, obs_mask, step)[0]

    changed = feats.clone()
    changed[:, 10:] += 1  # the unobserved frames, positions included
    assert torch.equal(diffusion.denoise(pos, poss, changed, poss, obs_mask, step)[0], out)
    changed = feats.clone()
    changed[:, :10, :, 2:] += 1  # the kinematics of the observed frames
    assert not torch.equal(diffusion.denoise(pos, poss, changed, poss, obs_mask, step)[0], out)

    pred_pos, pred_poss = diffusion.sample(feats, poss, obs_mask)
    assert pred_pos.shape == pos.shape and torch.equal(pred_pos[obs_mask], pos[obs_mask])
    assert all(torch.isfinite(v).all() for v in diffusion(feats, poss, obs_mask, step).values())


def test_denoiser_shapes():
    denoiser = JointDenoiser()
    n_params = sum(p.numel() for p in denoiser.parameters())
    for seq_len in (SEQ_LEN, 50):
        noise, logits = denoiser(torch.randn(2, seq_len, N_AGENTS, 7), torch.tensor([1, 50]))
        assert noise.shape == (2, seq_len, N_AGENTS, 2) and logits.shape == (2, seq_len, N_AGENTS)
    assert 5.0e6 < n_params < 6.0e6, n_params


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


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print(f"ok  {name}")
