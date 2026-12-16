from pathlib import Path
from typing import Dict, Tuple
import math
import numpy as np
import torch
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import cm


def compute_ns2d_invariants(
    omega: torch.Tensor,
    u: torch.Tensor,
    v: torch.Tensor,
    domain_length: float = 2.0 * math.pi,
) -> Dict[str, float]:
    """
    Computes domain-averaged kinetic energy Ec, enstrophy Omega, and palinstrophy P
    on a periodic 2D domain [0, L)^2.
    """
    n = omega.shape[-1]
    dx = domain_length / n
    kx = torch.fft.fftfreq(n, d=dx, device=omega.device, dtype=omega.dtype) * (2.0 * math.pi)
    ky = torch.fft.fftfreq(n, d=dx, device=omega.device, dtype=omega.dtype) * (2.0 * math.pi)
    ky_g, kx_g = torch.meshgrid(ky, kx, indexing="ij")

    w_hat = torch.fft.fft2(omega)
    dw_dx = torch.fft.ifft2(1j * kx_g * w_hat).real
    dw_dy = torch.fft.ifft2(1j * ky_g * w_hat).real

    ke = 0.5 * float((u ** 2 + v ** 2).mean().item())
    ens = 0.5 * float((omega ** 2).mean().item())
    pal = 0.5 * float((dw_dx ** 2 + dw_dy ** 2).mean().item())
    return {"ke": ke, "enstrophy": ens, "palinstrophy": pal}


def isotropic_energy_spectrum(
    u: torch.Tensor,
    v: torch.Tensor,
    domain_length: float = 2.0 * math.pi,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Computes the shell-averaged isotropic kinetic energy spectrum E(k)
    up to the 2/3 dealiasing cutoff wavenumber.
    """
    n = u.shape[-1]
    dx = domain_length / n
    kx = torch.fft.fftfreq(n, d=dx, device=u.device, dtype=u.dtype) * (2.0 * math.pi)
    ky = torch.fft.fftfreq(n, d=dx, device=u.device, dtype=u.dtype) * (2.0 * math.pi)
    ky_g, kx_g = torch.meshgrid(ky, kx, indexing="ij")
    k_mag = torch.sqrt(kx_g ** 2 + ky_g ** 2)

    u_hat = torch.fft.fft2(u) / (n * n)
    v_hat = torch.fft.fft2(v) / (n * n)
    e_2d = 0.5 * (u_hat.abs() ** 2 + v_hat.abs() ** 2)

    k_max = max(1, n // 3)
    k_bins = np.arange(1, k_max + 1, dtype=np.float64)
    e_k = np.zeros_like(k_bins)

    k_np = k_mag.detach().cpu().numpy()
    e_np = e_2d.detach().cpu().numpy()
    for idx, k_val in enumerate(k_bins):
        shell = (k_np >= k_val - 0.5) & (k_np < k_val + 0.5)
        e_k[idx] = e_np[shell].sum()

    return k_bins, e_k


def plot_vorticity_surface_3d(
    xx: torch.Tensor,
    yy: torch.Tensor,
    omega: torch.Tensor,
    u: torch.Tensor,
    v: torch.Tensor,
    output_path: Path,
    title: str = "2D Navier-Stokes Vorticity Sheet & Speed Field",
) -> Path:
    """
    Plots a 3D vorticity surface z = omega(x, y) colored by speed |u|
    with filled vorticity contours projected onto the bottom plane.
    """
    x_np = xx.detach().cpu().numpy()
    y_np = yy.detach().cpu().numpy()
    w_np = omega.detach().cpu().numpy()
    speed_np = torch.sqrt(u ** 2 + v ** 2).detach().cpu().numpy()

    norm = plt.Normalize(vmin=speed_np.min(), vmax=max(speed_np.max(), speed_np.min() + 1e-8))
    facecolors = cm.viridis(norm(speed_np))

    fig = plt.figure(figsize=(10, 7.5), dpi=160)
    ax = fig.add_subplot(111, projection="3d")

    ax.plot_surface(
        x_np,
        y_np,
        w_np,
        facecolors=facecolors,
        rstride=1,
        cstride=1,
        linewidth=0,
        antialiased=True,
        shade=False,
    )

    z_span = max(float(w_np.max() - w_np.min()), 1e-3)
    z_floor = float(w_np.min()) - 0.35 * z_span
    ax.contourf(x_np, y_np, w_np, zdir="z", offset=z_floor, levels=18, cmap="RdBu_r", alpha=0.85)
    ax.set_zlim(z_floor, float(w_np.max()) + 0.1 * z_span)

    mappable = cm.ScalarMappable(norm=norm, cmap=cm.viridis)
    mappable.set_array(speed_np)
    cbar = fig.colorbar(mappable, ax=ax, shrink=0.65, pad=0.1)
    cbar.set_label(r"Velocity magnitude $|\mathbf{u}|$")

    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_zlabel(r"Vorticity $\omega(x, y)$")
    ax.set_title(title)
    ax.view_init(elev=32, azim=-55)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)
    return output_path


def plot_energy_spectrum_spacetime_3d(
    k_bins: np.ndarray,
    times: np.ndarray,
    spectra_matrix: np.ndarray,
    output_path: Path,
    title: str = "Spatio-Temporal Kinetic Energy Cascade E(k, t)",
) -> Path:
    """
    Plots a 3D surface (k, t, log10 E(k, t)) showing spectral energy evolution over time.
    spectra_matrix has shape (T, K).
    """
    kk, tt = np.meshgrid(k_bins, times)
    log_e = np.log10(np.maximum(spectra_matrix, 1e-16))

    fig = plt.figure(figsize=(10, 7.5), dpi=160)
    ax = fig.add_subplot(111, projection="3d")
    surf = ax.plot_surface(kk, tt, log_e, cmap="plasma", edgecolor="none", antialiased=True)

    cbar = fig.colorbar(surf, ax=ax, shrink=0.65, pad=0.1)
    cbar.set_label(r"$\log_{10} E(k, t)$")

    ax.set_xlabel(r"Wavenumber $k$")
    ax.set_ylabel(r"Time $t$")
    ax.set_zlabel(r"$\log_{10} E(k, t)$")
    ax.set_title(title)
    ax.view_init(elev=28, azim=42)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)
    return output_path


def plot_invariants_trajectory_3d(
    ke: np.ndarray,
    enstrophy: np.ndarray,
    palinstrophy: np.ndarray,
    times: np.ndarray,
    output_path: Path,
    title: str = "3D Physical Invariants Phase Trajectory (Ec, Enstrophy, Palinstrophy)",
) -> Path:
    """
    Plots a time-colored 3D phase trajectory in (kinetic energy, enstrophy, palinstrophy) space.
    """
    fig = plt.figure(figsize=(9.5, 7.0), dpi=160)
    ax = fig.add_subplot(111, projection="3d")

    ax.plot(ke, enstrophy, palinstrophy, color="slategray", alpha=0.5, linewidth=1.2)
    sc = ax.scatter(ke, enstrophy, palinstrophy, c=times, cmap="cividis", s=28)

    cbar = fig.colorbar(sc, ax=ax, shrink=0.65, pad=0.1)
    cbar.set_label("Time t")

    ax.set_xlabel(r"Kinetic Energy $E_c$")
    ax.set_ylabel(r"Enstrophy $\Omega$")
    ax.set_zlabel(r"Palinstrophy $P$")
    ax.set_title(title)
    ax.view_init(elev=25, azim=-40)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)
    return output_path