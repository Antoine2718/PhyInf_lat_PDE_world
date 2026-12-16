import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class SpatialDifferentialOperators(nn.Module):
    """
    Opérateurs différentiels discrets 2D différentiables sur une grille (B, C, H, W).
    Supporte les conditions périodiques (circular) et Neumann (replicate), ainsi que
    la projection de Helmholtz-Hodge à divergence nulle.
    """

    def __init__(self, dx: float = 1.0 / 16.0, dy: float = 1.0 / 16.0, periodic: bool = True):
        super().__init__()
        self.dx = float(dx)
        self.dy = float(dy)
        self.periodic = periodic
        self.pad_mode = "circular" if periodic else "replicate"

    def grad_x(self, f: torch.Tensor) -> torch.Tensor:
        padded = F.pad(f, (1, 1, 0, 0), mode=self.pad_mode)
        return (padded[:, :, :, 2:] - padded[:, :, :, :-2]) / (2.0 * self.dx)

    def grad_y(self, f: torch.Tensor) -> torch.Tensor:
        padded = F.pad(f, (0, 0, 1, 1), mode=self.pad_mode)
        return (padded[:, :, 2:, :] - padded[:, :, :-2, :]) / (2.0 * self.dy)

    def laplacian(self, f: torch.Tensor) -> torch.Tensor:
        px = F.pad(f, (1, 1, 0, 0), mode=self.pad_mode)
        py = F.pad(f, (0, 0, 1, 1), mode=self.pad_mode)
        d2x = (px[:, :, :, 2:] - 2.0 * f + px[:, :, :, :-2]) / (self.dx ** 2)
        d2y = (py[:, :, 2:, :] - 2.0 * f + py[:, :, :-2, :]) / (self.dy ** 2)
        return d2x + d2y

    def divergence(self, u: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        return self.grad_x(u) + self.grad_y(v)

    def curl(self, u: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        return self.grad_x(v) - self.grad_y(u)

    def leray_projection(self, u: torch.Tensor, v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Projection de Helmholtz-Hodge périodique : retire le gradient d'un potentiel phi
        tel que grad_x(u_proj) + grad_y(v_proj) = 0 au sens des différences finies centrées.
        """
        _, _, h, w = u.shape
        device = u.device
        dtype = u.dtype

        kx = torch.fft.fftfreq(w, d=1.0, device=device, dtype=dtype) * (2.0 * math.pi)
        ky = torch.fft.fftfreq(h, d=1.0, device=device, dtype=dtype) * (2.0 * math.pi)
        ky_grid, kx_grid = torch.meshgrid(ky, kx, indexing="ij")

        # Symbole exact de la dérivée centrée d'ordre 2 : i * sin(k * dx) / dx
        sx = 1j * torch.sin(kx_grid) / self.dx
        sy = 1j * torch.sin(ky_grid) / self.dy
        denom = (torch.sin(kx_grid) / self.dx) ** 2 + (torch.sin(ky_grid) / self.dy) ** 2

        u_hat = torch.fft.fft2(u, dim=(-2, -1))
        v_hat = torch.fft.fft2(v, dim=(-2, -1))

        div_hat = sx * u_hat + sy * v_hat
        phi_hat = torch.zeros_like(div_hat)
        mask = denom > 1e-12
        phi_hat[:, :, mask] = -div_hat[:, :, mask] / denom[mask]

        u_proj = torch.fft.ifft2(u_hat - sx * phi_hat, dim=(-2, -1)).real
        v_proj = torch.fft.ifft2(v_hat - sy * phi_hat, dim=(-2, -1)).real
        return u_proj, v_proj


class LatentPDEResidual(nn.Module):
    """
    Calcule la tendance physique F_PDE(z_t, a_t) de l'état latent z = [u, v, p, r]
    et évalue le résidu discret (z_{t+1} - z_t)/dt - F_PDE(z_t, a_t).
    """

    def __init__(
        self,
        action_dim: int,
        dt: float = 0.05,
        dx: float = 1.0 / 16.0,
        dy: float = 1.0 / 16.0,
        init_nu: float = 0.02,
        init_kappa: float = 0.02,
        init_damping: float = -0.05,
        periodic: bool = True,
    ):
        super().__init__()
        self.dt = float(dt)
        self.ops = SpatialDifferentialOperators(dx=dx, dy=dy, periodic=periodic)

        self._raw_nu = nn.Parameter(torch.tensor(float(init_nu)).clamp(min=1e-4).log())
        self._raw_kappa = nn.Parameter(torch.tensor(float(init_kappa)).clamp(min=1e-4).log())
        self.gamma = nn.Parameter(torch.tensor(float(init_damping)))

        self.action_to_forcing = nn.Sequential(
            nn.Linear(action_dim, 32),
            nn.SiLU(),
            nn.Linear(32, 3),
        )

    @property
    def nu(self) -> torch.Tensor:
        return F.softplus(self._raw_nu) + 1e-4

    @property
    def kappa(self) -> torch.Tensor:
        return F.softplus(self._raw_kappa) + 1e-4

    def pde_rhs(self, z: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        u = z[:, 0:1]
        v = z[:, 1:2]
        p = z[:, 2:3]
        r = z[:, 3:4]

        du_dx, du_dy = self.ops.grad_x(u), self.ops.grad_y(u)
        dv_dx, dv_dy = self.ops.grad_x(v), self.ops.grad_y(v)
        dp_dx, dp_dy = self.ops.grad_x(p), self.ops.grad_y(p)

        act_f = self.action_to_forcing(action).view(z.size(0), 3, 1, 1)
        mod = 1.0 + 0.25 * torch.tanh(r)

        rhs_u = (
            -(u * du_dx + v * du_dy)
            - 0.25 * dp_dx
            + self.nu * self.ops.laplacian(u)
            + self.gamma * u
            + act_f[:, 0:1] * mod
        )
        rhs_v = (
            -(u * dv_dx + v * dv_dy)
            - 0.25 * dp_dy
            + self.nu * self.ops.laplacian(v)
            + self.gamma * v
            + act_f[:, 1:2] * mod
        )
        rhs_p = (
            -self.ops.divergence(p * u, p * v)
            + self.kappa * self.ops.laplacian(p)
            + act_f[:, 2:3]
        )
        rhs_r = -0.2 * r

        return torch.cat([rhs_u, rhs_v, rhs_p, rhs_r], dim=1)

    def residual(
        self,
        z_next: torch.Tensor,
        z_curr: torch.Tensor,
        action: torch.Tensor,
    ) -> torch.Tensor:
        """
        Résidu d'Euler explicite cohérent avec transition_step :
        R = (z_next - z_curr) / dt - F_PDE(z_curr, action).
        """
        time_deriv = (z_next - z_curr) / self.dt
        rhs = self.pde_rhs(z_curr, action)
        res = time_deriv - rhs
        return F.smooth_l1_loss(res, torch.zeros_like(res), beta=0.5)