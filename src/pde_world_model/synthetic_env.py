from typing import Optional, Tuple
import torch


class SyntheticFluidEnv:
    """
    Fast 2D nonlinear advection-diffusion simulator forced by an action (u_act, v_act)
    injecting a localized forcing impulse into the velocity field. Useful for quick
    smoke tests and debugging before running the pseudo-spectral Navier-Stokes solver.
    """

    def __init__(
        self,
        height: int = 64,
        width: int = 64,
        dt: float = 0.05,
        nu: float = 0.015,
        kappa: float = 0.015,
        state_clamp: float = 3.0,
        device: str = "cpu",
    ):
        self.height = height
        self.width = width
        self.dt = float(dt)
        self.nu = float(nu)
        self.kappa = float(kappa)
        self.state_clamp = float(state_clamp)
        self.device = torch.device(device)

        yy, xx = torch.meshgrid(
            torch.linspace(-1.0, 1.0, height, device=self.device),
            torch.linspace(-1.0, 1.0, width, device=self.device),
            indexing="ij",
        )
        self.xx = xx
        self.yy = yy
        self.dx = 2.0 / width
        self.dy = 2.0 / height

    def _laplacian(self, f: torch.Tensor) -> torch.Tensor:
        """Computes the 2D second-order centered finite-difference Laplacian with periodic wrapping."""
        d2x = (
            torch.roll(f, shifts=-1, dims=-1)
            - 2.0 * f
            + torch.roll(f, shifts=1, dims=-1)
        ) / (self.dx ** 2)
        d2y = (
            torch.roll(f, shifts=-1, dims=-2)
            - 2.0 * f
            + torch.roll(f, shifts=1, dims=-2)
        ) / (self.dy ** 2)
        return d2x + d2y

    def _grad_x(self, f: torch.Tensor) -> torch.Tensor:
        """Computes the centered first derivative along x with periodic boundary conditions."""
        return (torch.roll(f, shifts=-1, dims=-1) - torch.roll(f, shifts=1, dims=-1)) / (2.0 * self.dx)

    def _grad_y(self, f: torch.Tensor) -> torch.Tensor:
        """Computes the centered first derivative along y with periodic boundary conditions."""
        return (torch.roll(f, shifts=-1, dims=-2) - torch.roll(f, shifts=1, dims=-2)) / (2.0 * self.dy)

    def reset(
        self, batch_size: int, generator: Optional[torch.Generator] = None
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Samples a batch of initial states (u, v, p), each of shape (B, H, W)."""
        u = torch.zeros((batch_size, self.height, self.width), device=self.device)
        v = torch.zeros((batch_size, self.height, self.width), device=self.device)
        p = torch.zeros((batch_size, self.height, self.width), device=self.device)

        for b in range(batch_size):
            cx = torch.empty(1, device=self.device).uniform_(-0.4, 0.4, generator=generator).item()
            cy = torch.empty(1, device=self.device).uniform_(-0.4, 0.4, generator=generator).item()
            sigma = torch.empty(1, device=self.device).uniform_(0.18, 0.35, generator=generator).item()
            amp = torch.empty(1, device=self.device).uniform_(0.6, 1.2, generator=generator).item()

            blob = amp * torch.exp(
                -((self.xx - cx) ** 2 + (self.yy - cy) ** 2) / (2.0 * sigma ** 2)
            )
            u[b] = -blob * self.yy
            v[b] = blob * self.xx
            p[b] = blob

        return u, v, p

    def step(
        self,
        state: Tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        action: torch.Tensor,
    ) -> Tuple[Tuple[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]:
        """
        Advances state = (u, v, p) by one explicit Euler step under action (B, 2) in [-1, 1]^2.
        Returns ((u_next, v_next, p_next), obs_rgb) with obs_rgb of shape (B, 3, H, W) in [0, 1].
        """
        u, v, p = state
        ax = action[:, 0].view(-1, 1, 1)
        ay = action[:, 1].view(-1, 1, 1)

        forcing_mask = torch.exp(-(self.xx ** 2 + self.yy ** 2) / (2.0 * 0.35 ** 2)).unsqueeze(0)
        fx = 0.5 * ax * forcing_mask
        fy = 0.5 * ay * forcing_mask

        du_dt = (
            -(u * self._grad_x(u) + v * self._grad_y(u))
            - 0.25 * self._grad_x(p)
            + self.nu * self._laplacian(u)
            + fx
        )
        dv_dt = (
            -(u * self._grad_x(v) + v * self._grad_y(v))
            - 0.25 * self._grad_y(p)
            + self.nu * self._laplacian(v)
            + fy
        )
        dp_dt = (
            -(self._grad_x(p * u) + self._grad_y(p * v))
            + self.kappa * self._laplacian(p)
        )

        u_next = u + self.dt * du_dt
        v_next = v + self.dt * dv_dt
        p_next = p + self.dt * dp_dt

        if self.state_clamp > 0.0:
            u_next = torch.clamp(u_next, -self.state_clamp, self.state_clamp)
            v_next = torch.clamp(v_next, -self.state_clamp, self.state_clamp)
            p_next = torch.clamp(p_next, -self.state_clamp, self.state_clamp)

        obs = self.render(u_next, v_next, p_next)
        return (u_next, v_next, p_next), obs

    def render(self, u: torch.Tensor, v: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
        """Maps (u, v, p) fields into a 3-channel RGB tensor of shape (B, 3, H, W) in [0, 1]."""
        c0 = torch.sigmoid(2.0 * u)
        c1 = torch.sigmoid(2.0 * v)
        c2 = torch.sigmoid(2.0 * p)
        return torch.stack([c0, c1, c2], dim=1)

    def rollout_dataset(
        self,
        num_trajectories: int,
        seq_len: int,
        seed: Optional[int] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Generates (obs_seq, act_seq) with shapes (N, T, 3, H, W) and (N, T, 2),
        where act_seq[:, t] transitions the state from obs_seq[:, t] to obs_seq[:, t + 1].
        """
        gen = torch.Generator(device=self.device)
        if seed is not None:
            gen.manual_seed(seed)

        state = self.reset(num_trajectories, generator=gen)
        obs_list = [self.render(*state)]
        act_list = []
        prev_act = torch.zeros((num_trajectories, 2), device=self.device)

        for t in range(seq_len):
            noise = torch.randn((num_trajectories, 2), generator=gen, device=self.device) * 0.35
            act = torch.clamp(0.75 * prev_act + noise, -1.0, 1.0)
            act_list.append(act)

            if t < seq_len - 1:
                state, obs_next = self.step(state, act)
                obs_list.append(obs_next)

            prev_act = act

        obs_seq = torch.stack(obs_list, dim=1)
        act_seq = torch.stack(act_list, dim=1)
        return obs_seq, act_seq