from typing import Dict, Tuple
import torch
from torch.utils.data import DataLoader, TensorDataset

from .config import WorldModelConfig
from .world_model import PhysicsInformedLatentWorldModel


def split_trajectories(
    obs_data: torch.Tensor,
    act_data: torch.Tensor,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> Tuple[Tuple[torch.Tensor, torch.Tensor], Tuple[torch.Tensor, torch.Tensor], Tuple[torch.Tensor, torch.Tensor]]:
    """
    Découpe strictement par trajectoire (axe 0) sans fuite temporelle.
    """
    n = obs_data.size(0)
    gen = torch.Generator().manual_seed(seed)
    perm = torch.randperm(n, generator=gen)

    if n == 0:
        n_test = n_val = n_train = 0
    elif n == 1:
        n_test = n_val = 0
        n_train = 1
    else:
        n_test = max(1, int(round(n * test_ratio))) if test_ratio > 0 else 0
        n_val = max(1, int(round(n * val_ratio))) if val_ratio > 0 and n > 2 else 0
        n_test = min(n_test, n - 1)
        n_val = min(n_val, n - n_test - 1)
        n_train = n - n_val - n_test

    idx_train = perm[:n_train]
    idx_val = perm[n_train : n_train + n_val]
    idx_test = perm[n_train + n_val :]

    return (
        (obs_data[idx_train], act_data[idx_train]),
        (obs_data[idx_val], act_data[idx_val]),
        (obs_data[idx_test], act_data[idx_test]),
    )


@torch.no_grad()
def evaluate_world_model(
    model: PhysicsInformedLatentWorldModel,
    obs_data: torch.Tensor,
    act_data: torch.Tensor,
    cfg: WorldModelConfig,
) -> Dict[str, float]:
    if obs_data.size(0) == 0:
        return {}
    device = torch.device(cfg.device)
    model.eval()
    loader = DataLoader(TensorDataset(obs_data, act_data), batch_size=cfg.batch_size, shuffle=False)
    agg: Dict[str, float] = {}
    n_batches = 0
    for obs_b, act_b in loader:
        _, metrics = model.compute_loss(obs_b.to(device), act_b.to(device))
        for k, v in metrics.items():
            agg[k] = agg.get(k, 0.0) + v
        n_batches += 1
    return {f"val_{k}": v / max(n_batches, 1) for k, v in agg.items()}


def train_world_model(
    model: PhysicsInformedLatentWorldModel,
    obs_data: torch.Tensor,
    act_data: torch.Tensor,
    cfg: WorldModelConfig,
) -> Dict[str, float]:
    device = torch.device(cfg.device)
    model.to(device)

    (obs_tr, act_tr), (obs_va, act_va), _ = split_trajectories(
        obs_data, act_data, val_ratio=cfg.val_ratio, test_ratio=cfg.test_ratio, seed=cfg.seed
    )
    loader = DataLoader(TensorDataset(obs_tr, act_tr), batch_size=cfg.batch_size, shuffle=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

    last_metrics: Dict[str, float] = {}
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        agg: Dict[str, float] = {}
        num_batches = 0

        for obs_b, act_b in loader:
            optimizer.zero_grad(set_to_none=True)
            loss, metrics = model.compute_loss(obs_b.to(device), act_b.to(device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            optimizer.step()

            for k, v in metrics.items():
                agg[k] = agg.get(k, 0.0) + v
            num_batches += 1

        last_metrics = {k: v / max(num_batches, 1) for k, v in agg.items()}
        val_metrics = evaluate_world_model(model, obs_va, act_va, cfg)
        last_metrics.update(val_metrics)

    return last_metrics