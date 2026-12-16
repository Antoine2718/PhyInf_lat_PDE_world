import math
import torch
import pytest

from pde_world_model.config import WorldModelConfig, load_configs_from_yaml
from pde_world_model.pde_operators import SpatialDifferentialOperators
from pde_world_model.synthetic_env import SyntheticFluidEnv
from pde_world_model.trainer import split_trajectories, train_world_model
from pde_world_model.world_model import PhysicsInformedLatentWorldModel


def test_finite_difference_second_order_convergence():
    errors_grad = []
    errors_lap = []
    for n in (16, 32, 64):
        dx = 2.0 * math.pi / n
        ops = SpatialDifferentialOperators(dx=dx, dy=dx, periodic=True)
        x = torch.linspace(0.0, 2.0 * math.pi, n + 1)[:-1]
        yy, xx = torch.meshgrid(x, x, indexing="ij")
        f = (torch.sin(xx) * torch.cos(2.0 * yy)).view(1, 1, n, n)

        df_dx_exact = (torch.cos(xx) * torch.cos(2.0 * yy)).view(1, 1, n, n)
        lap_exact = (-5.0 * torch.sin(xx) * torch.cos(2.0 * yy)).view(1, 1, n, n)

        err_g = (ops.grad_x(f) - df_dx_exact).abs().max().item()
        err_l = (ops.laplacian(f) - lap_exact).abs().max().item()
        errors_grad.append(err_g)
        errors_lap.append(err_l)

    # Doubler la résolution doit diviser l'erreur par ~4 (ordre 2)
    assert errors_grad[0] / errors_grad[1] > 3.7
    assert errors_grad[1] / errors_grad[2] > 3.8
    assert errors_lap[0] / errors_lap[1] > 3.7
    assert errors_lap[1] / errors_lap[2] > 3.8


def test_leray_projection_divergence_free_and_idempotent():
    torch.manual_seed(0)
    ops = SpatialDifferentialOperators(dx=1.0 / 16.0, dy=1.0 / 16.0, periodic=True)
    u = torch.randn(4, 1, 16, 16, dtype=torch.float64)
    v = torch.randn(4, 1, 16, 16, dtype=torch.float64)

    u_p, v_p = ops.leray_projection(u, v)
    div_after = ops.divergence(u_p, v_p).abs().max().item()
    assert div_after < 1e-12

    u_pp, v_pp = ops.leray_projection(u_p, v_p)
    assert (u_pp - u_p).abs().max().item() < 1e-12
    assert (v_pp - v_p).abs().max().item() < 1e-12


def test_synthetic_env_temporal_alignment():
    env = SyntheticFluidEnv(height=32, width=32, dt=0.05)
    torch.manual_seed(123)
    obs_seq, act_seq = env.rollout_dataset(num_trajectories=2, seq_len=5, seed=123)

    # Rejouer manuellement depuis le même état initial
    torch.manual_seed(123)
    state0 = env.reset(2)
    assert torch.allclose(env.render(*state0), obs_seq[:, 0])

    state_curr = state0
    for t in range(4):
        state_curr, obs_expected = env.step(state_curr, act_seq[:, t])
        assert torch.allclose(obs_expected, obs_seq[:, t + 1], atol=1e-6)


def test_trajectory_split_disjoint_and_smoke_training():
    obs = torch.rand(20, 6, 3, 32, 32)
    act = torch.randn(20, 6, 2)
    (o_tr, _), (o_va, _), (o_te, _) = split_trajectories(obs, act, val_ratio=0.2, test_ratio=0.2, seed=7)
    assert o_tr.size(0) + o_va.size(0) + o_te.size(0) == 20
    assert o_tr.size(0) == 12 and o_va.size(0) == 4 and o_te.size(0) == 4

    obs_small = torch.rand(2, 3, 3, 32, 32)
    act_small = torch.randn(2, 3, 2)
    (o_tr_small, _), (o_va_small, _), (o_te_small, _) = split_trajectories(
        obs_small, act_small, val_ratio=0.15, test_ratio=0.15, seed=7
    )
    assert o_tr_small.size(0) == 1
    assert o_va_small.size(0) == 0
    assert o_te_small.size(0) == 1

    cfg = WorldModelConfig(
        img_size=(32, 32),
        latent_grid=(8, 8),
        dx=1.0 / 8.0,
        dy=1.0 / 8.0,
        seq_len=6,
        rollout_horizon=3,
        batch_size=4,
        epochs=2,
        div_free_projection=True,
    )
    wm = PhysicsInformedLatentWorldModel(cfg)
    metrics = train_world_model(wm, obs, act, cfg)
    assert all(torch.isfinite(torch.tensor(v)) for v in metrics.values())

    # Déterminisme en eval()
    wm.eval()
    z1, _ = wm.imagine_rollout(wm.encoder(obs[:2, 0])[0], act[:2, :3])
    z2, _ = wm.imagine_rollout(wm.encoder(obs[:2, 0])[0], act[:2, :3])
    assert torch.allclose(z1, z2)
    # Vérifie que la projection latente impose bien une divergence quasi-nulle
    assert metrics["latent_div_rms"] < 1e-5