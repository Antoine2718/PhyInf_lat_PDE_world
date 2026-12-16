from pathlib import Path
import numpy as np
import torch

from pde_world_model.spectral_ns2d import PeriodicPseudoSpectralNS2D, SpectralNSConfig
from pde_world_model.viz_3d import (
    compute_ns2d_invariants,
    isotropic_energy_spectrum,
    plot_energy_spectrum_spacetime_3d,
    plot_invariants_trajectory_3d,
    plot_vorticity_surface_3d,
)


def test_generate_3d_navier_stokes_diagnostic_plots(tmp_path: Path):
    out_dir = Path("artifacts/plots_3d")
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Double couche de cisaillement : enroulement de Kelvin-Helmholtz (64x64 rapide sur CPU)
    cfg_sl = SpectralNSConfig(grid_size=64, nu=5e-4, dt=0.05, dtype=torch.float64)
    solver_sl = PeriodicPseudoSpectralNS2D(cfg_sl)
    w_sl = solver_sl.ic_shear_layer(batch_size=1, delta=0.06, pert=0.08, seed=42).squeeze(0)
    w_sl_t = solver_sl.advance(w_sl, dt_total=1.2)
    _, u_sl, v_sl = solver_sl.streamfunction_and_velocity(w_sl_t)

    p1 = plot_vorticity_surface_3d(
        solver_sl.xx,
        solver_sl.yy,
        w_sl_t,
        u_sl,
        v_sl,
        out_dir / "shear_layer_vorticity_3d.png",
        title="Double Shear Layer (t = 1.2): 3D Vorticity Sheet & Speed Field",
    )
    assert p1.exists() and p1.stat().st_size > 10_000

    # 2. Turbulence 2D décroissante : spectre spatio-temporel E(k, t) & trajectoire 3D des invariants
    cfg_turb = SpectralNSConfig(grid_size=64, nu=1e-3, dt=0.05, dtype=torch.float64)
    solver_turb = PeriodicPseudoSpectralNS2D(cfg_turb)
    w = solver_turb.ic_decaying_turbulence(batch_size=1, k_peak=5, energy_scale=2.0, seed=7).squeeze(0)

    num_steps = 16
    dt_obs = 0.05
    times = []
    spectra = []
    kes, enss, pals = [], [], []

    for step in range(num_steps + 1):
        t_curr = step * dt_obs
        _, u, v = solver_turb.streamfunction_and_velocity(w)
        inv = compute_ns2d_invariants(w, u, v, cfg_turb.domain_length)
        k_bins, e_k = isotropic_energy_spectrum(u, v, cfg_turb.domain_length)

        times.append(t_curr)
        spectra.append(e_k)
        kes.append(inv["ke"])
        enss.append(inv["enstrophy"])
        pals.append(inv["palinstrophy"])

        if step < num_steps:
            w = solver_turb.advance(w, dt_total=dt_obs)

    times_arr = np.array(times)
    spectra_mat = np.stack(spectra, axis=0)

    p2 = plot_energy_spectrum_spacetime_3d(
        k_bins,
        times_arr,
        spectra_mat,
        out_dir / "turbulence_spectrum_spacetime_3d.png",
    )
    p3 = plot_invariants_trajectory_3d(
        np.array(kes),
        np.array(enss),
        np.array(pals),
        times_arr,
        out_dir / "turbulence_invariants_3d.png",
    )

    assert p2.exists() and p2.stat().st_size > 10_000
    assert p3.exists() and p3.stat().st_size > 10_000
    # Vérifie que la dissipation visqueuse réduit l'énergie et l'enstrophie sur l'horizon
    assert kes[-1] < kes[0]
    assert enss[-1] < enss[0]