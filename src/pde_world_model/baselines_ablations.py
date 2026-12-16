from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import WorldModelConfig
from .networks import NeuralTransitionOperator, SpatialDecoder, SpatialEncoder
from .pde_operators import LatentPDEResidual, SpatialDifferentialOperators
from .spectral_ns2d import PeriodicPseudoSpectralNS2D, SpectralNSConfig


@dataclass
class AblationFlags:
    """Configuration flags for controlled architecture and physics ablations."""

    use_pde_residual: bool = True
    use_explicit_operator: bool = True
    use_neural_block: bool = True
    div_free_projection: bool = False


class SpectralConv2d(nn.Module):
    """2D Fourier layer for a Fourier Neural Operator (FNO) baseline."""

    def __init__(self, in_channels: int, out_channels: int, modes_x: int = 8, modes_y: int = 8):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.modes_x = modes_x
        self.modes_y = modes_y

        scale = 1.0 / max(in_channels * out_channels, 1)
        self.weights_pos = nn.Parameter(
            scale * torch.randn(in_channels, out_channels, modes_x, modes_y, dtype=torch.cfloat)
        )
        self.weights_neg = nn.Parameter(
            scale * torch.randn(in_channels, out_channels, modes_x, modes_y, dtype=torch.cfloat)
        )

    def _compl_mul2d(self, input_hat: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        # input_hat: (B, C_in, H, W_freq), weights: (C_in, C_out, Mx, My)
        return torch.einsum("bixy,ioxy->boxy", input_hat, weights)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, _, h, w = x.shape
        x_hat = torch.fft.rfft2(x, dim=(-2, -1))
        out_hat = torch.zeros(
            (b, self.out_channels, h, x_hat.size(-1)),
            device=x.device,
            dtype=torch.cfloat,
        )

        mx = min(self.modes_x, h // 2)
        my = min(self.modes_y, x_hat.size(-1))

        out_hat[:, :, :mx, :my] = self._compl_mul2d(
            x_hat[:, :, :mx, :my], self.weights_pos[:, :, :mx, :my]
        )
        out_hat[:, :, -mx:, :my] = self._compl_mul2d(
            x_hat[:, :, -mx:, :my], self.weights_neg[:, :, :mx, :my]
        )
        return torch.fft.irfft2(out_hat, s=(h, w), dim=(-2, -1))


class FNOBaselineWorldModel(nn.Module):
    """Action-conditioned 2D Fourier Neural Operator baseline on the latent/observation grid."""

    def __init__(self, cfg: WorldModelConfig, width: int = 32, modes: int = 6):
        super().__init__()
        self.cfg = cfg
        self.encoder = SpatialEncoder(
            in_channels=cfg.in_channels,
            img_size=cfg.img_size,
            latent_grid=cfg.latent_grid,
            hidden_dim=cfg.hidden_dim,
            latent_channels=4,
            periodic=cfg.periodic_latent,
        )
        self.decoder = SpatialDecoder(
            out_channels=cfg.in_channels,
            img_size=cfg.img_size,
            latent_grid=cfg.latent_grid,
            hidden_dim=cfg.hidden_dim,
            latent_channels=4,
            periodic=cfg.periodic_latent,
        )
        self.act_proj = nn.Sequential(
            nn.Linear(cfg.action_dim, width),
            nn.SiLU(),
            nn.Linear(width, width),
        )
        self.lift = nn.Conv2d(4 + width, width, kernel_size=1)
        self.spec1 = SpectralConv2d(width, width, modes_x=modes, modes_y=modes)
        self.w1 = nn.Conv2d(width, width, kernel_size=1)
        self.spec2 = SpectralConv2d(width, width, modes_x=modes, modes_y=modes)
        self.w2 = nn.Conv2d(width, width, kernel_size=1)
        self.proj = nn.Conv2d(width, 4, kernel_size=1)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def transition_step(self, z: torch.Tensor, action: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        b, _, h, w = z.shape
        a_emb = self.act_proj(action).view(b, -1, 1, 1).expand(b, -1, h, w)
        feat = F.silu(self.lift(torch.cat([z, a_emb], dim=1)))
        feat = F.silu(self.spec1(feat) + self.w1(feat))
        feat = self.spec2(feat) + self.w2(feat)
        delta = self.proj(feat)
        z_next = z + self.cfg.dt * delta
        if self.cfg.state_clamp > 0:
            z_next = torch.clamp(z_next, -self.cfg.state_clamp, self.cfg.state_clamp)
        dummy_rhs = torch.zeros_like(z)
        return z_next, dummy_rhs

    def imagine_rollout(
        self, z_init: torch.Tensor, actions: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        horizon = actions.size(1)
        z_curr = z_init
        z_traj = [z_curr]
        obs_traj = [self.decoder(z_curr)]
        for t in range(horizon):
            z_curr, _ = self.transition_step(z_curr, actions[:, t])
            z_traj.append(z_curr)
            obs_traj.append(self.decoder(z_curr))
        return torch.stack(z_traj, dim=1), torch.stack(obs_traj, dim=1)

    def compute_loss(
        self, obs_seq: torch.Tensor, act_seq: torch.Tensor
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        b, seq_len, c, h, w = obs_seq.shape
        flat_obs = obs_seq.reshape(b * seq_len, c, h, w)
        z_post, mean, logvar = self.encoder(flat_obs)
        z_post = z_post.reshape(b, seq_len, 4, *self.cfg.latent_grid)
        mean = mean.reshape(b, seq_len, 4, *self.cfg.latent_grid)
        logvar = logvar.reshape(b, seq_len, 4, *self.cfg.latent_grid)

        rec_obs = self.decoder(z_post.reshape(b * seq_len, 4, *self.cfg.latent_grid)).reshape(b, seq_len, c, h, w)
        loss_rec = F.mse_loss(rec_obs, obs_seq)

        z_curr = z_post[:, :-1].reshape(b * (seq_len - 1), 4, *self.cfg.latent_grid)
        z_target = z_post[:, 1:].reshape(b * (seq_len - 1), 4, *self.cfg.latent_grid)
        act_step = act_seq[:, : seq_len - 1].reshape(b * (seq_len - 1), self.cfg.action_dim)

        z_pred, _ = self.transition_step(z_curr, act_step)
        loss_dyn = F.mse_loss(z_pred, z_target.detach()) + 0.25 * F.mse_loss(z_pred, z_target)
        loss_reg = 1e-3 * (mean.pow(2).mean() + (logvar.exp() - 1.0 - logvar).mean())

        h_roll = min(self.cfg.rollout_horizon, seq_len - 1)
        if h_roll > 0:
            _, obs_imag = self.imagine_rollout(z_post[:, 0], act_seq[:, :h_roll])
            loss_roll = F.mse_loss(obs_imag[:, 1:], obs_seq[:, 1 : 1 + h_roll])
        else:
            loss_roll = torch.tensor(0.0, device=obs_seq.device)

        total_loss = (
            self.cfg.w_rec * loss_rec
            + self.cfg.w_dyn * loss_dyn
            + self.cfg.w_rollout * loss_roll
            + loss_reg
        )
        metrics = {
            "loss": float(total_loss.item()),
            "rec": float(loss_rec.item()),
            "dyn": float(loss_dyn.item()),
            "pde": 0.0,
            "roll": float(loss_roll.item()),
            "nu": 0.0,
            "kappa": 0.0,
            "gamma": 0.0,
            "latent_div_rms": 0.0,
        }
        return total_loss, metrics


class AblatableLatentWorldModel(nn.Module):
    """
    Unified latent model supporting:
    - Pure neural latent CNN baseline (use_explicit_operator=False, use_neural_block=True, use_pde_residual=False)
    - Ablation without PDE residual loss (use_pde_residual=False)
    - Ablation without explicit finite-difference operator (use_explicit_operator=False)
    - Ablation without neural transition block (use_neural_block=False)
    - Divergence-free Leray projection toggle (div_free_projection=True/False)
    """

    def __init__(self, cfg: WorldModelConfig, flags: AblationFlags):
        super().__init__()
        self.cfg = cfg
        self.flags = flags

        self.encoder = SpatialEncoder(
            in_channels=cfg.in_channels,
            img_size=cfg.img_size,
            latent_grid=cfg.latent_grid,
            hidden_dim=cfg.hidden_dim,
            latent_channels=4,
            periodic=cfg.periodic_latent,
        )
        self.decoder = SpatialDecoder(
            out_channels=cfg.in_channels,
            img_size=cfg.img_size,
            latent_grid=cfg.latent_grid,
            hidden_dim=cfg.hidden_dim,
            latent_channels=4,
            periodic=cfg.periodic_latent,
        )
        self.pde_module = LatentPDEResidual(
            action_dim=cfg.action_dim,
            dt=cfg.dt,
            dx=cfg.dx,
            dy=cfg.dy,
            init_nu=cfg.init_nu,
            init_kappa=cfg.init_kappa,
            init_damping=cfg.init_damping,
            periodic=cfg.periodic_latent,
        )
        self.neural_transition = NeuralTransitionOperator(
            action_dim=cfg.action_dim,
            latent_channels=4,
            hidden_channels=32,
            periodic=cfg.periodic_latent,
        )

    def _project_div_free(self, z: torch.Tensor) -> torch.Tensor:
        if not self.flags.div_free_projection:
            return z
        u_proj, v_proj = self.pde_module.ops.leray_projection(z[:, 0:1], z[:, 1:2])
        return torch.cat([u_proj, v_proj, z[:, 2:]], dim=1)

    def transition_step(self, z: torch.Tensor, action: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        z_in = self._project_div_free(z)
        if self.flags.use_explicit_operator:
            rhs_pde = self.pde_module.pde_rhs(z_in, action)
        else:
            rhs_pde = torch.zeros_like(z_in)

        if self.flags.use_neural_block:
            nn_corr = self.neural_transition(z_in, action)
        else:
            nn_corr = torch.zeros_like(z_in)

        z_next = z_in + self.cfg.dt * (rhs_pde + nn_corr)
        z_next = self._project_div_free(z_next)
        if self.cfg.state_clamp > 0:
            z_next = torch.clamp(z_next, -self.cfg.state_clamp, self.cfg.state_clamp)
        return z_next, rhs_pde

    def imagine_rollout(
        self, z_init: torch.Tensor, actions: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        horizon = actions.size(1)
        z_curr = self._project_div_free(z_init)
        z_traj = [z_curr]
        obs_traj = [self.decoder(z_curr)]
        for t in range(horizon):
            z_curr, _ = self.transition_step(z_curr, actions[:, t])
            z_traj.append(z_curr)
            obs_traj.append(self.decoder(z_curr))
        return torch.stack(z_traj, dim=1), torch.stack(obs_traj, dim=1)

    def compute_loss(
        self, obs_seq: torch.Tensor, act_seq: torch.Tensor
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        b, seq_len, c, h, w = obs_seq.shape
        flat_obs = obs_seq.reshape(b * seq_len, c, h, w)
        z_post, mean, logvar = self.encoder(flat_obs)
        z_post = z_post.reshape(b, seq_len, 4, *self.cfg.latent_grid)
        mean = mean.reshape(b, seq_len, 4, *self.cfg.latent_grid)
        logvar = logvar.reshape(b, seq_len, 4, *self.cfg.latent_grid)

        rec_obs = self.decoder(z_post.reshape(b * seq_len, 4, *self.cfg.latent_grid)).reshape(b, seq_len, c, h, w)
        loss_rec = F.mse_loss(rec_obs, obs_seq)

        z_curr = z_post[:, :-1].reshape(b * (seq_len - 1), 4, *self.cfg.latent_grid)
        z_target = z_post[:, 1:].reshape(b * (seq_len - 1), 4, *self.cfg.latent_grid)
        act_step = act_seq[:, : seq_len - 1].reshape(b * (seq_len - 1), self.cfg.action_dim)

        z_pred, _ = self.transition_step(z_curr, act_step)
        loss_dyn = F.mse_loss(z_pred, z_target.detach()) + 0.25 * F.mse_loss(z_pred, z_target)

        if self.flags.use_pde_residual and self.flags.use_explicit_operator:
            loss_pde = self.pde_module.residual(z_pred, z_curr, act_step)
            w_pde_eff = self.cfg.w_pde
        else:
            loss_pde = torch.tensor(0.0, device=obs_seq.device)
            w_pde_eff = 0.0

        loss_reg = 1e-3 * (mean.pow(2).mean() + (logvar.exp() - 1.0 - logvar).mean())

        h_roll = min(self.cfg.rollout_horizon, seq_len - 1)
        if h_roll > 0:
            _, obs_imag = self.imagine_rollout(z_post[:, 0], act_seq[:, :h_roll])
            loss_roll = F.mse_loss(obs_imag[:, 1:], obs_seq[:, 1 : 1 + h_roll])
        else:
            loss_roll = torch.tensor(0.0, device=obs_seq.device)

        total_loss = (
            self.cfg.w_rec * loss_rec
            + self.cfg.w_dyn * loss_dyn
            + w_pde_eff * loss_pde
            + self.cfg.w_rollout * loss_roll
            + loss_reg
        )

        div_rms = float(
            self.pde_module.ops.divergence(z_pred[:, 0:1], z_pred[:, 1:2]).pow(2).mean().sqrt().item()
        )
        metrics = {
            "loss": float(total_loss.item()),
            "rec": float(loss_rec.item()),
            "dyn": float(loss_dyn.item()),
            "pde": float(loss_pde.item()),
            "roll": float(loss_roll.item()),
            "nu": float(self.pde_module.nu.item()),
            "kappa": float(self.pde_module.kappa.item()),
            "gamma": float(self.pde_module.gamma.item()),
            "latent_div_rms": div_rms,
        }
        return total_loss, metrics


class CoarseSolverBaseline:
    """Coarse-grid pseudo-spectral solver baseline for speed-vs-accuracy comparison."""

    def __init__(self, coarse_grid: int = 16, nu: float = 1e-3, dt: float = 0.05, device: str = "cpu"):
        cfg = SpectralNSConfig(
            grid_size=coarse_grid,
            nu=nu,
            dt=dt,
            cfl_adv=0.5,
            cfl_diff=0.5,
            device=device,
            dtype=torch.float64,
        )
        self.solver = PeriodicPseudoSpectralNS2D(cfg)

    def rollout_vorticity(
        self, omega_0: torch.Tensor, actions: torch.Tensor, dt_step: float
    ) -> torch.Tensor:
        """
        omega_0: (B, N_coarse, N_coarse)
        actions: (B, H, 2)
        Returns trajectory of shape (B, H + 1, N_coarse, N_coarse).
        """
        curr = omega_0.to(dtype=torch.float64, device=self.solver.device)
        traj = [curr]
        for t in range(actions.size(1)):
            curr = self.solver.advance(curr, dt_total=dt_step, action=actions[:, t])
            traj.append(curr)
        return torch.stack(traj, dim=1)


def persistence_rollout(obs_0: torch.Tensor, horizon: int) -> torch.Tensor:
    """Zero-learning persistence baseline: x_hat_{t+k} = x_0 for all k in 0..horizon."""
    return obs_0.unsqueeze(1).expand(-1, horizon + 1, -1, -1, -1).clone()