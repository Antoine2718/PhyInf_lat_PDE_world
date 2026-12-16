from dataclasses import dataclass
import math
from typing import Optional, Tuple
import torch


@dataclass
class SpectralNSConfig:
    """Configuration for the 2D periodic pseudo-spectral Navier-Stokes solver."""

    grid_size: int = 64
    domain_length: float = 2.0 * math.pi
    nu: float = 1e-3
    dt: float = 0.01
    cfl_adv: float = 0.3
    cfl_diff: float = 0.2
    forcing_k: int = 4
    forcing_scale: float = 0.5
    device: str = "cpu"
    dtype: torch.dtype = torch.float64


class PeriodicPseudoSpectralNS2D:
    """
    2D incompressible Navier-Stokes solver in vorticity-streamfunction formulation
    on a periodic square domain [0, L)^2 using RK4, 2/3 dealiasing, and CFL sub-stepping.
    """

    def __init__(self, cfg: SpectralNSConfig):
        self.cfg = cfg
        self.device = torch.device(cfg.device)
        self.dtype = cfg.dtype
        n = cfg.grid_size
        l = cfg.domain_length

        self.dx = l / n
        self.dy = l / n

        x_1d = torch.linspace(0.0, l, n + 1, device=self.device, dtype=self.dtype)[:-1]
        y_1d = torch.linspace(0.0, l, n + 1, device=self.device, dtype=self.dtype)[:-1]
        self.yy, self.xx = torch.meshgrid(y_1d, x_1d, indexing="ij")

        # Spectral wavenumbers for periodic domain [0, L)^2
        kx_1d = torch.fft.fftfreq(n, d=self.dx, device=self.device) * (2.0 * math.pi)
        ky_1d = torch.fft.fftfreq(n, d=self.dy, device=self.device) * (2.0 * math.pi)
        self.ky, self.kx = torch.meshgrid(ky_1d, kx_1d, indexing="ij")

        k2 = self.kx ** 2 + self.ky ** 2
        self.k2 = k2
        self.inv_k2 = torch.zeros_like(k2)
        nonzero = k2 > 0
        self.inv_k2[nonzero] = 1.0 / k2[nonzero]

        # Orszag 2/3 dealiasing mask
        k_max = (n // 2) * (2.0 * math.pi / l)
        cutoff = (2.0 / 3.0) * k_max
        dealias = (self.kx.abs() <= cutoff) & (self.ky.abs() <= cutoff)
        self.dealias_mask = dealias.to(dtype=self.dtype)

        # Controllable physical forcing basis modes
        kf = cfg.forcing_k * (2.0 * math.pi / l)
        self.phi1 = torch.cos(kf * self.yy)
        self.phi2 = torch.sin(kf * self.xx) * torch.cos(kf * self.yy)

    def dealias_hat(self, f_hat: torch.Tensor) -> torch.Tensor:
        """Applies the 2/3 dealiasing filter in Fourier space."""
        return f_hat * self.dealias_mask

    def streamfunction_and_velocity(
        self, omega: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Computes streamfunction psi and divergence-free velocity (u, v) from vorticity omega.
        omega: (..., N, N) -> returns (psi, u, v) each of shape (..., N, N).
        """
        omega_hat = torch.fft.fft2(omega, dim=(-2, -1))
        psi_hat = self.dealias_hat(-omega_hat * self.inv_k2)

        u_hat = 1j * self.ky * psi_hat
        v_hat = -1j * self.kx * psi_hat

        psi = torch.fft.ifft2(psi_hat, dim=(-2, -1)).real
        u = torch.fft.ifft2(u_hat, dim=(-2, -1)).real
        v = torch.fft.ifft2(v_hat, dim=(-2, -1)).real
        return psi, u, v

    def forcing_field(self, action: Optional[torch.Tensor]) -> torch.Tensor:
        """Builds the vorticity forcing field f_omega from action (..., 2) in [-1, 1]^2."""
        if action is None:
            return torch.zeros_like(self.xx)
        a0 = action[..., 0].view(*action.shape[:-1], 1, 1).to(dtype=self.dtype, device=self.device)
        a1 = action[..., 1].view(*action.shape[:-1], 1, 1).to(dtype=self.dtype, device=self.device)
        return self.cfg.forcing_scale * (a0 * self.phi1 + a1 * self.phi2)

    def rhs(self, omega: torch.Tensor, forcing: torch.Tensor) -> torch.Tensor:
        """Evaluates d(omega)/dt = -(u d_x omega + v d_y omega) + nu lap(omega) + forcing."""
        _, u, v = self.streamfunction_and_velocity(omega)
        omega_hat = torch.fft.fft2(omega, dim=(-2, -1))
        omega_hat_clean = self.dealias_hat(omega_hat)

        domega_dx = torch.fft.ifft2(1j * self.kx * omega_hat_clean, dim=(-2, -1)).real
        domega_dy = torch.fft.ifft2(1j * self.ky * omega_hat_clean, dim=(-2, -1)).real
        lap_omega = torch.fft.ifft2(-self.k2 * omega_hat_clean, dim=(-2, -1)).real

        adv = u * domega_dx + v * domega_dy
        adv_hat = self.dealias_hat(torch.fft.fft2(adv, dim=(-2, -1)))
        adv_clean = torch.fft.ifft2(adv_hat, dim=(-2, -1)).real

        return -adv_clean + self.cfg.nu * lap_omega + forcing

    def compute_cfl_dt(self, omega: torch.Tensor, target_dt: float) -> float:
        """Computes a stable sub-step dt respecting advective and diffusive CFL limits."""
        _, u, v = self.streamfunction_and_velocity(omega)
        u_max = float(torch.sqrt(u ** 2 + v ** 2).max().item())
        h_min = min(self.dx, self.dy)

        dt_adv = self.cfg.cfl_adv * h_min / (u_max + 1e-8)
        dt_diff = self.cfg.cfl_diff * (h_min ** 2) / (4.0 * max(self.cfg.nu, 1e-12))
        return max(min(target_dt, dt_adv, dt_diff), 1e-7)

    def rk4_substep(self, omega: torch.Tensor, dt: float, forcing: torch.Tensor) -> torch.Tensor:
        """Performs a single classical 4th-order Runge-Kutta (RK4) step."""
        k1 = self.rhs(omega, forcing)
        k2 = self.rhs(omega + 0.5 * dt * k1, forcing)
        k3 = self.rhs(omega + 0.5 * dt * k2, forcing)
        k4 = self.rhs(omega + dt * k3, forcing)
        return omega + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

    def advance(
        self,
        omega: torch.Tensor,
        dt_total: float,
        action: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Advances vorticity omega over dt_total using CFL-controlled RK4 sub-steps."""
        forcing = self.forcing_field(action)
        remaining = float(dt_total)
        curr = omega
        while remaining > 1e-12:
            step_dt = min(remaining, self.compute_cfl_dt(curr, remaining))
            curr = self.rk4_substep(curr, step_dt, forcing)
            remaining -= step_dt
        return curr

    def taylor_green_exact(self, t: float) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Analytical Taylor-Green vortex on [0, 2*pi)^2: omega(x,y,t) = 2*cos(x)*cos(y)*exp(-2*nu*t)."""
        decay = math.exp(-2.0 * self.cfg.nu * t)
        omega = 2.0 * torch.cos(self.xx) * torch.cos(self.yy) * decay
        u = -torch.cos(self.xx) * torch.sin(self.yy) * decay
        v = torch.sin(self.xx) * torch.cos(self.yy) * decay
        return omega, u, v

    def ic_taylor_green(self, batch_size: int, amp: float = 1.0) -> torch.Tensor:
        """Initial vorticity for the 2D Taylor-Green vortex regime."""
        w0, _, _ = self.taylor_green_exact(0.0)
        return (amp * w0).unsqueeze(0).expand(batch_size, -1, -1).clone()

    def ic_shear_layer(
        self, batch_size: int, delta: float = 0.05, pert: float = 0.05, seed: Optional[int] = None
    ) -> torch.Tensor:
        """Initial vorticity for the periodic double shear layer regime."""
        gen = torch.Generator(device=self.device)
        if seed is not None:
            gen.manual_seed(seed)

        l = self.cfg.domain_length
        y = self.yy
        x = self.xx
        u = torch.where(
            y <= 0.5 * l,
            torch.tanh((y - 0.25 * l) / delta),
            torch.tanh((0.75 * l - y) / delta),
        )
        phase = torch.rand((batch_size, 1, 1), generator=gen, device=self.device, dtype=self.dtype) * 2.0 * math.pi
        v = pert * torch.sin(x.unsqueeze(0) + phase)

        u_hat = torch.fft.fft2(u.unsqueeze(0).expand(batch_size, -1, -1), dim=(-2, -1))
        v_hat = torch.fft.fft2(v, dim=(-2, -1))
        w_hat = self.dealias_hat(1j * self.kx * v_hat - 1j * self.ky * u_hat)
        return torch.fft.ifft2(w_hat, dim=(-2, -1)).real

    def ic_decaying_turbulence(
        self, batch_size: int, k_peak: int = 6, energy_scale: float = 1.0, seed: Optional[int] = None
    ) -> torch.Tensor:
        """Initial vorticity for the band-limited decaying 2D turbulence regime."""
        gen = torch.Generator(device=self.device)
        if seed is not None:
            gen.manual_seed(seed)

        n = self.cfg.grid_size
        k_mag = torch.sqrt(self.k2)
        env = torch.exp(-0.5 * ((k_mag - k_peak) / 2.0) ** 2) * self.dealias_mask
        env[0, 0] = 0.0

        real_part = torch.randn((batch_size, n, n), generator=gen, device=self.device, dtype=self.dtype)
        imag_part = torch.randn((batch_size, n, n), generator=gen, device=self.device, dtype=self.dtype)
        w_hat = self.dealias_hat((real_part + 1j * imag_part) * env.unsqueeze(0))
        omega = torch.fft.ifft2(w_hat, dim=(-2, -1)).real

        rms = torch.sqrt((omega ** 2).mean(dim=(-2, -1), keepdim=True)).clamp(min=1e-8)
        return energy_scale * (omega / rms)

    def ic_kolmogorov(self, batch_size: int, pert: float = 0.1, seed: Optional[int] = None) -> torch.Tensor:
        """Initial vorticity for the perturbed Kolmogorov flow regime."""
        gen = torch.Generator(device=self.device)
        if seed is not None:
            gen.manual_seed(seed)

        kf = self.cfg.forcing_k * (2.0 * math.pi / self.cfg.domain_length)
        base = -kf * torch.cos(kf * self.yy).unsqueeze(0).expand(batch_size, -1, -1).clone()
        noise = pert * torch.randn(
            (batch_size, self.cfg.grid_size, self.cfg.grid_size),
            generator=gen,
            device=self.device,
            dtype=self.dtype,
        )
        w_hat = self.dealias_hat(torch.fft.fft2(base + noise, dim=(-2, -1)))
        return torch.fft.ifft2(w_hat, dim=(-2, -1)).real