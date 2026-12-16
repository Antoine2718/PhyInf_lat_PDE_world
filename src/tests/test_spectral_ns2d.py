import math
import torch
import pytest

from pde_world_model.spectral_ns2d import PeriodicPseudoSpectralNS2D, SpectralNSConfig
from pde_world_model.viz_3d import compute_ns2d_invariants


def test_spectral_incompressibility_and_viscous_dissipation():
    cfg = SpectralNSConfig(grid_size=32, nu=5e-3, dt=0.02, dtype=torch.float64)
    solver = PeriodicPseudoSpectralNS2D(cfg)

    omega = solver.ic_decaying_turbulence(batch_size=1, k_peak=4, energy_scale=1.0, seed=11).squeeze(0)
    _, u, v = solver.streamfunction_and_velocity(omega)

    # Divergence spectrale nulle à la précision machine
    u_hat = torch.fft.fft2(u)
    v_hat = torch.fft.fft2(v)
    div_spec = torch.fft.ifft2(1j * solver.kx * u_hat + 1j * solver.ky * v_hat).real
    assert div_spec.abs().max().item() < 1e-13

    inv0 = compute_ns2d_invariants(omega, u, v, cfg.domain_length)
    omega_t = solver.advance(omega, dt_total=0.4, action=None)
    _, u_t, v_t = solver.streamfunction_and_velocity(omega_t)
    inv1 = compute_ns2d_invariants(omega_t, u_t, v_t, cfg.domain_length)

    # En 2D périodique visqueux non forcé, l'énergie et l'enstrophie décroissent strictement
    assert inv1["ke"] < inv0["ke"]
    assert inv1["enstrophy"] < inv0["enstrophy"]


def test_taylor_green_analytical_and_rk4_temporal_convergence():
    # Avec dt grand forcé via cfl grand pour tester l'ordre RK4 pur sur Taylor-Green
    errors = []
    for dt_step in (0.05, 0.025, 0.0125):
        cfg = SpectralNSConfig(
            grid_size=32,
            nu=0.05,
            dt=dt_step,
            cfl_adv=10.0,
            cfl_diff=10.0,
            dtype=torch.float64,
        )
        solver = PeriodicPseudoSpectralNS2D(cfg)
        w, _, _ = solver.taylor_green_exact(0.0)
        t_final = 0.5
        steps = int(round(t_final / dt_step))
        for _ in range(steps):
            w = solver.rk4_substep(w, dt_step, torch.zeros_like(w))
        w_exact, _, _ = solver.taylor_green_exact(t_final)
        rel_err = (torch.norm(w - w_exact) / torch.norm(w_exact)).item()
        errors.append(rel_err)

    # Ordre 4 attendu : rapport ~ 2^4 = 16 quand dt est divisé par 2
    assert errors[0] / errors[1] > 14.5
    assert errors[1] / errors[2] > 14.5
    assert errors[-1] < 1e-9


def test_all_four_regimes_and_controlled_forcing():
    cfg = SpectralNSConfig(grid_size=32, nu=1e-3, dt=0.02, dtype=torch.float64)
    solver = PeriodicPseudoSpectralNS2D(cfg)

    w_tg = solver.ic_taylor_green(batch_size=2)
    w_sl = solver.ic_shear_layer(batch_size=2, seed=1)
    w_dt = solver.ic_decaying_turbulence(batch_size=2, seed=2)
    w_ko = solver.ic_kolmogorov(batch_size=2, seed=3)

    for w in (w_tg, w_sl, w_dt, w_ko):
        assert w.shape == (2, 32, 32)
        assert torch.isfinite(w).all()

    # Vérifier que l'action injecte bien de l'énergie/vorticité par rapport à l'action nulle
    act_zero = torch.zeros(2, 2, dtype=torch.float64)
    act_nonzero = torch.tensor([[1.0, -0.8], [0.5, 0.9]], dtype=torch.float64)
    w_unforced = solver.advance(w_ko, dt_total=0.2, action=act_zero)
    w_forced = solver.advance(w_ko, dt_total=0.2, action=act_nonzero)
    assert torch.norm(w_forced - w_unforced).item() > 1e-2