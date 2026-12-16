import argparse
import json
import math
import time
from pathlib import Path
from typing import Dict, List, Tuple
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from pde_world_model.baselines_ablations import (
    AblatableLatentWorldModel,
    AblationFlags,
    CoarseSolverBaseline,
    FNOBaselineWorldModel,
    persistence_rollout,
)
from pde_world_model.config import PlannerConfig, WorldModelConfig
from pde_world_model.spectral_ns2d import PeriodicPseudoSpectralNS2D, SpectralNSConfig
from pde_world_model.trainer import split_trajectories, train_world_model
from pde_world_model.viz_3d import (
    compute_ns2d_invariants,
    isotropic_energy_spectrum,
    plot_energy_spectrum_spacetime_3d,
    plot_invariants_trajectory_3d,
    plot_vorticity_surface_3d,
)


def state_to_obs_3ch(
    omega: torch.Tensor, u: torch.Tensor, v: torch.Tensor, target_hw: Tuple[int, int]
) -> torch.Tensor:
    """
    Converts (omega, u, v) of shape (..., H, W) into a 3-channel spatial tensor (..., 3, H_out, W_out)
    resized cleanly without saturating sigmoid compression.
    """
    stacked = torch.stack([u, v, omega], dim=-3).to(dtype=torch.float32)
    lead_shape = stacked.shape[:-3]
    flat = stacked.reshape(-1, 3, stacked.size(-2), stacked.size(-1))
    if flat.shape[-2:] != target_hw:
        flat = torch.nn.functional.interpolate(flat, size=target_hw, mode="bilinear", align_corners=False)
    return flat.reshape(*lead_shape, 3, target_hw[0], target_hw[1])


def generate_ns2d_dataset(
    solver: PeriodicPseudoSpectralNS2D,
    regime: str,
    num_trajectories: int,
    seq_len: int,
    dt_obs: float,
    target_hw: Tuple[int, int],
    seed: int,
    action_scale: float = 1.0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Generates (obs_seq, act_seq, omega_seq) for a given NS2D regime.
    act_seq[:, t] advances omega from t to t+1.
    """
    gen = torch.Generator(device=solver.device).manual_seed(seed)
    if regime == "taylor_green":
        amp = (0.8 + 0.4 * torch.rand((num_trajectories, 1, 1), generator=gen, device=solver.device, dtype=solver.dtype))
        omega = solver.ic_taylor_green(num_trajectories, amp=1.0) * amp
    elif regime == "shear_layer":
        omega = solver.ic_shear_layer(num_trajectories, delta=0.06, pert=0.06, seed=seed)
    elif regime == "decaying_turbulence":
        omega = solver.ic_decaying_turbulence(num_trajectories, k_peak=5, energy_scale=1.5, seed=seed)
    elif regime == "kolmogorov":
        omega = solver.ic_kolmogorov(num_trajectories, pert=0.15, seed=seed)
    else:
        raise ValueError(f"Unknown regime: {regime}")

    obs_list = []
    act_list = []
    omega_list = [omega.clone()]
    prev_act = torch.zeros((num_trajectories, 2), device=solver.device, dtype=solver.dtype)

    _, u0, v0 = solver.streamfunction_and_velocity(omega)
    obs_list.append(state_to_obs_3ch(omega, u0, v0, target_hw))

    for t in range(seq_len):
        eps = torch.randn((num_trajectories, 2), generator=gen, device=solver.device, dtype=solver.dtype) * 0.35
        act = torch.clamp(0.75 * prev_act + eps, -1.0, 1.0) * action_scale
        act_list.append(act)
        if t < seq_len - 1:
            omega = solver.advance(omega, dt_total=dt_obs, action=act)
            _, u_next, v_next = solver.streamfunction_and_velocity(omega)
            obs_list.append(state_to_obs_3ch(omega, u_next, v_next, target_hw))
            omega_list.append(omega.clone())
        prev_act = act

    return (
        torch.stack(obs_list, dim=1),
        torch.stack(act_list, dim=1).to(dtype=torch.float32),
        torch.stack(omega_list, dim=1).to(dtype=torch.float32),
    )


def relative_l2_by_horizon(pred_seq: torch.Tensor, target_seq: torch.Tensor) -> List[float]:
    """
    pred_seq, target_seq: (B, H+1, C, H_img, W_img)
    Returns relative L2 error for each step k = 1 .. H.
    """
    errs = []
    for k in range(1, target_seq.size(1)):
        num = torch.linalg.vector_norm((pred_seq[:, k] - target_seq[:, k]).reshape(target_seq.size(0), -1), dim=-1)
        den = torch.linalg.vector_norm(target_seq[:, k].reshape(target_seq.size(0), -1), dim=-1).clamp(min=1e-8)
        errs.append(float((num / den).mean().item()))
    return errs


def planning_objective_true_solver(
    solver: PeriodicPseudoSpectralNS2D,
    omega_0: torch.Tensor,
    actions_seq: torch.Tensor,
    dt_obs: float,
    effort_weight: float = 0.02,
) -> float:
    """
    True-solver objective: maximize final kinetic energy at horizon H minus quadratic action effort.
    Lower cost is better.
    """
    w = omega_0.clone()
    for t in range(actions_seq.size(0)):
        w = solver.advance(w, dt_total=dt_obs, action=actions_seq[t].unsqueeze(0))
    _, u_h, v_h = solver.streamfunction_and_velocity(w)
    ke_h = 0.5 * float((u_h ** 2 + v_h ** 2).mean().item())
    effort = effort_weight * float((actions_seq ** 2).mean().item())
    return -ke_h + effort


@torch.no_grad()
def plan_cem_latent(
    model: torch.nn.Module,
    obs_0: torch.Tensor,
    cfg: PlannerConfig,
    effort_weight: float = 0.02,
    seed: int = 0,
) -> Tuple[torch.Tensor, float]:
    """Optimizes action sequence in latent space via CEM to maximize decoded kinetic energy."""
    model.eval()
    gen = torch.Generator(device=obs_0.device).manual_seed(seed)
    if obs_0.ndim == 3:
        obs_0 = obs_0.unsqueeze(0)
    z0, _, _ = model.encoder(obs_0)

    mean = torch.zeros((cfg.horizon, model.cfg.action_dim), device=obs_0.device)
    std = torch.ones((cfg.horizon, model.cfg.action_dim), device=obs_0.device) * 0.5

    for _ in range(cfg.cem_iters):
        eps = torch.randn(
            (cfg.num_samples, cfg.horizon, model.cfg.action_dim),
            generator=gen,
            device=obs_0.device,
        )
        actions = torch.clamp(mean.unsqueeze(0) + std.unsqueeze(0) * eps, cfg.action_min, cfg.action_max)
        _, obs_traj = model.imagine_rollout(z0.expand(cfg.num_samples, -1, -1, -1), actions)
        # Channel 0 and 1 correspond to u and v in state_to_obs_3ch
        u_end = obs_traj[:, -1, 0]
        v_end = obs_traj[:, -1, 1]
        ke_end = 0.5 * (u_end ** 2 + v_end ** 2).mean(dim=(-2, -1))
        effort = effort_weight * (actions ** 2).mean(dim=(1, 2))
        costs = -ke_end + effort

        elite_idx = torch.topk(costs, k=cfg.num_elites, largest=False).indices
        elites = actions[elite_idx]
        mean = elites.mean(dim=0)
        std = elites.std(dim=0).clamp(min=0.05)

    best_seq = torch.clamp(mean, cfg.action_min, cfg.action_max)
    return best_seq, float(costs[elite_idx[0]].item())


def plan_cem_true_solver(
    solver: PeriodicPseudoSpectralNS2D,
    omega_0: torch.Tensor,
    horizon: int,
    dt_obs: float,
    num_samples: int = 32,
    num_elites: int = 6,
    cem_iters: int = 3,
    effort_weight: float = 0.02,
    seed: int = 0,
) -> Tuple[torch.Tensor, float]:
    """Reference CEM planner rolling out directly on the true pseudo-spectral NS2D solver."""
    gen = torch.Generator(device=solver.device).manual_seed(seed)
    mean = torch.zeros((horizon, 2), device=solver.device, dtype=solver.dtype)
    std = torch.ones((horizon, 2), device=solver.device, dtype=solver.dtype) * 0.5

    best_seq = mean.clone()
    best_cost = float("inf")

    for _ in range(cem_iters):
        eps = torch.randn((num_samples, horizon, 2), generator=gen, device=solver.device, dtype=solver.dtype)
        cand = torch.clamp(mean.unsqueeze(0) + std.unsqueeze(0) * eps, -1.0, 1.0)
        costs = []
        for i in range(num_samples):
            c = planning_objective_true_solver(solver, omega_0, cand[i], dt_obs=dt_obs, effort_weight=effort_weight)
            costs.append(c)
        costs_t = torch.tensor(costs, device=solver.device, dtype=solver.dtype)
        elite_idx = torch.topk(costs_t, k=num_elites, largest=False).indices
        elites = cand[elite_idx]
        mean = elites.mean(dim=0)
        std = elites.std(dim=0).clamp(min=0.05)
        if float(costs_t[elite_idx[0]].item()) < best_cost:
            best_cost = float(costs_t[elite_idx[0]].item())
            best_seq = elites[0].clone()

    return best_seq, best_cost


def plot_horizon_and_planning_summary(
    horizons: List[int],
    l2_curves: Dict[str, Tuple[np.ndarray, np.ndarray]],
    planning_costs: Dict[str, Tuple[float, float]],
    out_path: Path,
) -> None:
    """Generates a two-panel summary figure: L2 relative error vs. horizon and CEM true-solver costs."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8), dpi=160)

    for label, (mean_arr, std_arr) in l2_curves.items():
        h_arr = np.array(horizons[: len(mean_arr)])
        ax1.plot(h_arr, mean_arr, marker="o", label=label)
        ax1.fill_between(h_arr, np.maximum(mean_arr - std_arr, 1e-8), mean_arr + std_arr, alpha=0.18)

    ax1.set_yscale("log")
    ax1.set_xlabel("Rollout Horizon Step k")
    ax1.set_ylabel("Relative L2 Error (log scale)")
    ax1.set_title("Multi-Horizon Forecast Error (Mean ± Std)")
    ax1.legend(fontsize=8)
    ax1.grid(True, which="both", alpha=0.3)

    names = list(planning_costs.keys())
    means = [planning_costs[k][0] for k in names]
    stds = [planning_costs[k][1] for k in names]
    x_pos = np.arange(len(names))
    ax2.bar(x_pos, means, yerr=stds, capsize=4, alpha=0.85)
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(names, rotation=20, ha="right", fontsize=8.5)
    ax2.set_ylabel("True-Solver Objective Cost (lower is better)")
    ax2.set_title("Planning Evaluated on True NS2D Solver")
    ax2.grid(True, axis="y", alpha=0.3)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def build_model_variant(variant_name: str, cfg: WorldModelConfig) -> torch.nn.Module:
    if variant_name == "fno":
        return FNOBaselineWorldModel(cfg)
    if variant_name == "latent_cnn_no_pde":
        return AblatableLatentWorldModel(
            cfg, AblationFlags(use_pde_residual=False, use_explicit_operator=False, use_neural_block=True, div_free_projection=False)
        )
    if variant_name == "hybrid_pde":
        return AblatableLatentWorldModel(
            cfg, AblationFlags(use_pde_residual=True, use_explicit_operator=True, use_neural_block=True, div_free_projection=False)
        )
    if variant_name == "hybrid_pde_div_free":
        return AblatableLatentWorldModel(
            cfg, AblationFlags(use_pde_residual=True, use_explicit_operator=True, use_neural_block=True, div_free_projection=True)
        )
    if variant_name == "abl_no_pde_loss":
        return AblatableLatentWorldModel(
            cfg, AblationFlags(use_pde_residual=False, use_explicit_operator=True, use_neural_block=True, div_free_projection=False)
        )
    if variant_name == "abl_no_explicit_op":
        return AblatableLatentWorldModel(
            cfg, AblationFlags(use_pde_residual=True, use_explicit_operator=False, use_neural_block=True, div_free_projection=False)
        )
    if variant_name == "abl_no_neural_block":
        return AblatableLatentWorldModel(
            cfg, AblationFlags(use_pde_residual=True, use_explicit_operator=True, use_neural_block=False, div_free_projection=False)
        )
    raise ValueError(f"Unknown model variant: {variant_name}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run NS2D Physics-Informed Latent World Model benchmark.")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 101, 202, 303, 404])
    parser.add_argument("--grid-size", type=int, default=32)
    parser.add_argument("--img-size", type=int, default=32)
    parser.add_argument("--latent-grid", type=int, default=8)
    parser.add_argument("--num-traj", type=int, default=64)
    parser.add_argument("--seq-len", type=int, default=10)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--dt-obs", type=float, default=0.05)
    parser.add_argument("--nu-train", type=float, default=2e-3)
    parser.add_argument("--nu-ood", type=float, default=2e-4)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output-dir", type=str, default="artifacts/benchmark_run")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    solver_cfg = SpectralNSConfig(
        grid_size=args.grid_size,
        nu=args.nu_train,
        dt=0.01,
        device=args.device,
        dtype=torch.float64,
    )
    solver = PeriodicPseudoSpectralNS2D(solver_cfg)

    variants = [
        "latent_cnn_no_pde",
        "fno",
        "hybrid_pde",
        "hybrid_pde_div_free",
        "abl_no_pde_loss",
        "abl_no_explicit_op",
        "abl_no_neural_block",
    ]

    wm_cfg = WorldModelConfig(
        in_channels=3,
        img_size=(args.img_size, args.img_size),
        latent_grid=(args.latent_grid, args.latent_grid),
        dx=1.0 / args.latent_grid,
        dy=1.0 / args.latent_grid,
        dt=args.dt_obs,
        rollout_horizon=min(5, args.seq_len - 1),
        batch_size=16,
        seq_len=args.seq_len,
        epochs=args.epochs,
        device=args.device,
        seed=args.seeds[0],
    )

    per_variant_l2: Dict[str, List[List[float]]] = {v: [] for v in variants}
    per_variant_ood_nu_l2: Dict[str, List[float]] = {v: [] for v in variants}
    per_variant_ood_ic_l2: Dict[str, List[float]] = {v: [] for v in variants}
    per_variant_train_sec: Dict[str, List[float]] = {v: [] for v in variants}
    cem_costs: List[float] = []
    zero_costs: List[float] = []
    random_costs: List[float] = []
    ref_cem_costs: List[float] = []

    for seed in args.seeds:
        torch.manual_seed(seed)
        obs_all, act_all, _ = generate_ns2d_dataset(
            solver, "decaying_turbulence", args.num_traj, args.seq_len, args.dt_obs, (args.img_size, args.img_size), seed
        )
        (obs_tr, act_tr), _, (obs_te, act_te) = split_trajectories(obs_all, act_all, val_ratio=0.15, test_ratio=0.15, seed=seed)

        # OOD viscosity dataset
        solver_ood_nu = PeriodicPseudoSpectralNS2D(
            SpectralNSConfig(grid_size=args.grid_size, nu=args.nu_ood, dt=0.01, device=args.device, dtype=torch.float64)
        )
        obs_ood_nu, act_ood_nu, _ = generate_ns2d_dataset(
            solver_ood_nu,
            "decaying_turbulence",
            max(8, args.num_traj // 4),
            args.seq_len,
            args.dt_obs,
            (args.img_size, args.img_size),
            seed + 1000,
        )

        # OOD initial condition dataset (double shear layer)
        obs_ood_ic, act_ood_ic, _ = generate_ns2d_dataset(
            solver,
            "shear_layer",
            max(8, args.num_traj // 4),
            args.seq_len,
            args.dt_obs,
            (args.img_size, args.img_size),
            seed + 2000,
        )

        h_eval = args.seq_len - 1
        for v_name in variants:
            run_cfg = WorldModelConfig(**{**wm_cfg.__dict__, "seed": seed})
            model = build_model_variant(v_name, run_cfg)
            t0 = time.perf_counter()
            train_world_model(model, obs_tr, act_tr, run_cfg)
            per_variant_train_sec[v_name].append(time.perf_counter() - t0)

            model.eval()
            with torch.no_grad():
                z0_te, _, _ = model.encoder(obs_te[:, 0].to(args.device))
                _, pred_te = model.imagine_rollout(z0_te, act_te[:, :h_eval].to(args.device))
                per_variant_l2[v_name].append(relative_l2_by_horizon(pred_te.cpu(), obs_te[:, : h_eval + 1].cpu()))

                z0_nu, _, _ = model.encoder(obs_ood_nu[:, 0].to(args.device))
                _, pred_nu = model.imagine_rollout(z0_nu, act_ood_nu[:, :h_eval].to(args.device))
                per_variant_ood_nu_l2[v_name].append(float(np.mean(relative_l2_by_horizon(pred_nu.cpu(), obs_ood_nu[:, : h_eval + 1].cpu()))))

                z0_ic, _, _ = model.encoder(obs_ood_ic[:, 0].to(args.device))
                _, pred_ic = model.imagine_rollout(z0_ic, act_ood_ic[:, :h_eval].to(args.device))
                per_variant_ood_ic_l2[v_name].append(float(np.mean(relative_l2_by_horizon(pred_ic.cpu(), obs_ood_ic[:, : h_eval + 1].cpu()))))

        # Evaluate planning on true NS2D solver using hybrid_pde_div_free
        planner_model = build_model_variant("hybrid_pde_div_free", WorldModelConfig(**{**wm_cfg.__dict__, "seed": seed}))
        train_world_model(planner_model, obs_tr, act_tr, WorldModelConfig(**{**wm_cfg.__dict__, "seed": seed}))
        w_eval = solver.ic_decaying_turbulence(batch_size=1, k_peak=5, energy_scale=1.5, seed=seed + 500).squeeze(0)
        _, u_e, v_e = solver.streamfunction_and_velocity(w_eval)
        obs_eval = state_to_obs_3ch(w_eval, u_e, v_e, (args.img_size, args.img_size)).to(args.device)

        p_horizon = min(6, args.seq_len - 1)
        cem_cfg = PlannerConfig(horizon=p_horizon, num_samples=64, num_elites=8, cem_iters=3)
        seq_cem, _ = plan_cem_latent(planner_model, obs_eval, cem_cfg, seed=seed)
        cem_costs.append(planning_objective_true_solver(solver, w_eval, seq_cem.cpu(), dt_obs=args.dt_obs))
        zero_costs.append(
            planning_objective_true_solver(solver, w_eval, torch.zeros((p_horizon, 2), dtype=solver.dtype), dt_obs=args.dt_obs)
        )

        # Random shooting with equal budget (num_samples * cem_iters)
        total_budget = cem_cfg.num_samples * cem_cfg.cem_iters
        gen_rs = torch.Generator().manual_seed(seed + 777)
        rand_seqs = torch.empty((total_budget, p_horizon, 2), dtype=solver.dtype).uniform_(-1.0, 1.0, generator=gen_rs)
        best_rs = min(planning_objective_true_solver(solver, w_eval, rand_seqs[i], dt_obs=args.dt_obs) for i in range(total_budget))
        random_costs.append(best_rs)

        # Reference CEM directly on true solver (smaller sample budget for CPU tractability)
        seq_ref, _ = plan_cem_true_solver(
            solver, w_eval, horizon=p_horizon, dt_obs=args.dt_obs, num_samples=16, num_elites=4, cem_iters=2, seed=seed
        )
        ref_cem_costs.append(planning_objective_true_solver(solver, w_eval, seq_ref.cpu(), dt_obs=args.dt_obs))

    # Persistence baseline over seeds
    pers_curves = []
    for seed in args.seeds:
        obs_all, _, _ = generate_ns2d_dataset(
            solver, "decaying_turbulence", args.num_traj, args.seq_len, args.dt_obs, (args.img_size, args.img_size), seed
        )
        _, _, (obs_te, _) = split_trajectories(obs_all, obs_all[:, :, :2, 0, 0], val_ratio=0.15, test_ratio=0.15, seed=seed)
        pred_p = persistence_rollout(obs_te[:, 0], args.seq_len - 1)
        pers_curves.append(relative_l2_by_horizon(pred_p, obs_te))

    summary: Dict[str, dict] = {}
    l2_curves_plot: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}

    p_arr = np.array(pers_curves)
    l2_curves_plot["persistence"] = (p_arr.mean(axis=0), p_arr.std(axis=0))
    summary["persistence"] = {
        "final_horizon_l2_mean": float(p_arr[:, -1].mean()),
        "final_horizon_l2_std": float(p_arr[:, -1].std()),
    }

    for v_name in variants:
        arr = np.array(per_variant_l2[v_name])
        l2_curves_plot[v_name] = (arr.mean(axis=0), arr.std(axis=0))
        summary[v_name] = {
            "final_horizon_l2_mean": float(arr[:, -1].mean()),
            "final_horizon_l2_std": float(arr[:, -1].std()),
            "ood_visc_l2_mean": float(np.mean(per_variant_ood_nu_l2[v_name])),
            "ood_visc_l2_std": float(np.std(per_variant_ood_nu_l2[v_name])),
            "ood_ic_l2_mean": float(np.mean(per_variant_ood_ic_l2[v_name])),
            "ood_ic_l2_std": float(np.std(per_variant_ood_ic_l2[v_name])),
            "train_sec_mean": float(np.mean(per_variant_train_sec[v_name])),
            "train_sec_std": float(np.std(per_variant_train_sec[v_name])),
        }

    planning_summary = {
        "zero_action": (float(np.mean(zero_costs)), float(np.std(zero_costs))),
        "random_shooting": (float(np.mean(random_costs)), float(np.std(random_costs))),
        "latent_cem_true_eval": (float(np.mean(cem_costs)), float(np.std(cem_costs))),
        "true_solver_cem_ref": (float(np.mean(ref_cem_costs)), float(np.std(ref_cem_costs))),
    }

    plot_horizon_and_planning_summary(
        list(range(1, args.seq_len)),
        l2_curves_plot,
        planning_summary,
        out_dir / "fig1_horizon_and_planning.png",
    )

    # Generate 3D vorticity sheet and 3D spatio-temporal energy spectrum figures
    w_sl = solver.ic_shear_layer(batch_size=1, delta=0.06, pert=0.06, seed=args.seeds[0]).squeeze(0)
    w_sl_t = solver.advance(w_sl, dt_total=0.8)
    _, u_sl, v_sl = solver.streamfunction_and_velocity(w_sl_t)
    plot_vorticity_surface_3d(
        solver.xx, solver.yy, w_sl_t, u_sl, v_sl, out_dir / "fig2_shear_layer_vorticity_3d.png"
    )

    w_dt = solver.ic_decaying_turbulence(batch_size=1, k_peak=5, energy_scale=1.5, seed=args.seeds[0]).squeeze(0)
    times_list, spec_list, ke_list, ens_list, pal_list = [], [], [], [], []
    for step in range(args.seq_len):
        _, u_s, v_s = solver.streamfunction_and_velocity(w_dt)
        inv_s = compute_ns2d_invariants(w_dt, u_s, v_s, solver_cfg.domain_length)
        k_bins, e_k = isotropic_energy_spectrum(u_s, v_s, solver_cfg.domain_length)
        times_list.append(step * args.dt_obs)
        spec_list.append(e_k)
        ke_list.append(inv_s["ke"])
        ens_list.append(inv_s["enstrophy"])
        pal_list.append(inv_s["palinstrophy"])
        if step < args.seq_len - 1:
            w_dt = solver.advance(w_dt, dt_total=args.dt_obs)

    plot_energy_spectrum_spacetime_3d(
        k_bins, np.array(times_list), np.stack(spec_list, axis=0), out_dir / "fig3_spectrum_spacetime_3d.png"
    )
    plot_invariants_trajectory_3d(
        np.array(ke_list), np.array(ens_list), np.array(pal_list), np.array(times_list), out_dir / "fig4_invariants_3d.png"
    )

    results_payload = {
        "seeds": args.seeds,
        "models": summary,
        "planning_true_solver": {k: {"mean": v[0], "std": v[1]} for k, v in planning_summary.items()},
    }
    (out_dir / "results.json").write_text(json.dumps(results_payload, indent=2), encoding="utf-8")
    print(f"Benchmark completed. Artifacts saved to: {out_dir}")


if __name__ == "__main__":
    main()