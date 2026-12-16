from typing import Dict, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import WorldModelConfig
from .networks import NeuralTransitionOperator, SpatialDecoder, SpatialEncoder
from .pde_operators import LatentPDEResidual


class PhysicsInformedLatentWorldModel(nn.Module):
    def __init__(self, cfg: WorldModelConfig):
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

    def _maybe_project(self, z: torch.Tensor) -> torch.Tensor:
        if not self.cfg.div_free_projection:
            return z
        u_proj, v_proj = self.pde_module.ops.leray_projection(z[:, 0:1], z[:, 1:2])
        return torch.cat([u_proj, v_proj, z[:, 2:]], dim=1)

    def transition_step(self, z: torch.Tensor, action: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        z_in = self._maybe_project(z)
        rhs_pde = self.pde_module.pde_rhs(z_in, action)
        nn_corr = self.neural_transition(z_in, action)
        z_next = z_in + self.cfg.dt * (rhs_pde + nn_corr)
        z_next = self._maybe_project(z_next)
        if self.cfg.state_clamp > 0:
            z_next = torch.clamp(z_next, -self.cfg.state_clamp, self.cfg.state_clamp)
        return z_next, rhs_pde

    def imagine_rollout(
        self, z_init: torch.Tensor, actions: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        z_init: (B, 4, H_z, W_z) à t=0
        actions: (B, H_roll, action_dim) où actions[:, t] gouverne z_t -> z_{t+1}
        """
        horizon = actions.size(1)
        z_curr = self._maybe_project(z_init)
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
        """
        obs_seq: (B, T, C, H, W)
        act_seq: (B, T, action_dim) ou (B, T-1, action_dim) où act_seq[:, t] mène de obs[:, t] à obs[:, t+1].
        """
        b, seq_len, c, h, w = obs_seq.shape
        flat_obs = obs_seq.reshape(b * seq_len, c, h, w)
        z_post, mean, logvar = self.encoder(flat_obs)
        z_post = z_post.reshape(b, seq_len, 4, *self.cfg.latent_grid)
        mean = mean.reshape(b, seq_len, 4, *self.cfg.latent_grid)
        logvar = logvar.reshape(b, seq_len, 4, *self.cfg.latent_grid)

        rec_obs = self.decoder(z_post.reshape(b * seq_len, 4, *self.cfg.latent_grid)).reshape(b, seq_len, c, h, w)
        loss_rec = F.mse_loss(rec_obs, obs_seq)

        # Transitions t = 0 .. T-2 : a_t fait passer de z_t à z_{t+1}
        z_curr = z_post[:, :-1].reshape(b * (seq_len - 1), 4, *self.cfg.latent_grid)
        z_target = z_post[:, 1:].reshape(b * (seq_len - 1), 4, *self.cfg.latent_grid)
        act_transitions = act_seq[:, : seq_len - 1].reshape(b * (seq_len - 1), self.cfg.action_dim)

        z_pred, _ = self.transition_step(z_curr, act_transitions)
        loss_dyn = F.mse_loss(z_pred, z_target.detach()) + 0.25 * F.mse_loss(z_pred, z_target)
        loss_pde = self.pde_module.residual(z_pred, z_curr, act_transitions)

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
            + self.cfg.w_pde * loss_pde
            + self.cfg.w_rollout * loss_roll
            + loss_reg
        )

        div_norm = float(self.pde_module.ops.divergence(z_pred[:, 0:1], z_pred[:, 1:2]).pow(2).mean().sqrt().item())
        metrics = {
            "loss": float(total_loss.item()),
            "rec": float(loss_rec.item()),
            "dyn": float(loss_dyn.item()),
            "pde": float(loss_pde.item()),
            "roll": float(loss_roll.item()),
            "nu": float(self.pde_module.nu.item()),
            "kappa": float(self.pde_module.kappa.item()),
            "gamma": float(self.pde_module.gamma.item()),
            "latent_div_rms": div_norm,
        }
        return total_loss, metrics