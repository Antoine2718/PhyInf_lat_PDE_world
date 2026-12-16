from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any, Dict, Tuple, Union
import yaml


@dataclass
class WorldModelConfig:
    # Dimensions d'entrée et de grille latente structurée
    in_channels: int = 3
    img_size: Tuple[int, int] = (64, 64)
    latent_grid: Tuple[int, int] = (16, 16)
    action_dim: int = 2
    hidden_dim: int = 64

    # Paramètres spatio-temporels et physiques initiaux
    dt: float = 0.05
    dx: float = 1.0 / 16.0
    dy: float = 1.0 / 16.0
    init_nu: float = 0.02
    init_kappa: float = 0.02
    init_damping: float = -0.05
    periodic_latent: bool = True
    div_free_projection: bool = False
    state_clamp: float = 10.0

    # Poids des termes de perte
    w_rec: float = 1.0
    w_dyn: float = 1.0
    w_pde: float = 0.5
    w_rollout: float = 0.5
    rollout_horizon: int = 6

    # Entraînement & découpage
    batch_size: int = 32
    seq_len: int = 16
    lr: float = 3e-4
    weight_decay: float = 1e-4
    grad_clip: float = 10.0
    epochs: int = 25
    val_ratio: float = 0.15
    test_ratio: float = 0.15
    device: str = "cpu"
    seed: int = 42


@dataclass
class PlannerConfig:
    horizon: int = 8
    num_samples: int = 128
    num_elites: int = 16
    cem_iters: int = 4
    action_min: float = -1.0
    action_max: float = 1.0
    target_pos: Tuple[float, float] = (0.25, 0.25)


def load_configs_from_yaml(
    yaml_path: Union[str, Path]
) -> Tuple[WorldModelConfig, PlannerConfig, Dict[str, Any]]:
    """Charge WorldModelConfig et PlannerConfig depuis un fichier YAML."""
    with open(yaml_path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}

    wm_kwargs: Dict[str, Any] = {}
    for section in ("model", "physics", "loss_weights", "training"):
        wm_kwargs.update(raw.get(section, {}))

    if "img_size" in wm_kwargs:
        wm_kwargs["img_size"] = tuple(wm_kwargs["img_size"])
    if "latent_grid" in wm_kwargs:
        wm_kwargs["latent_grid"] = tuple(wm_kwargs["latent_grid"])
        # Cohérence automatique dx, dy sur domaine unitaire si non précisé
        if "dx" not in wm_kwargs:
            wm_kwargs["dx"] = 1.0 / wm_kwargs["latent_grid"][1]
        if "dy" not in wm_kwargs:
            wm_kwargs["dy"] = 1.0 / wm_kwargs["latent_grid"][0]

    if wm_kwargs.get("device") == "auto":
        import torch
        wm_kwargs["device"] = "cuda" if torch.cuda.is_available() else "cpu"

    valid_wm = {f.name for f in fields(WorldModelConfig)}
    wm_cfg = WorldModelConfig(**{k: v for k, v in wm_kwargs.items() if k in valid_wm})

    pl_raw = dict(raw.get("planner", {}))
    if "target_pos" in pl_raw:
        pl_raw["target_pos"] = tuple(pl_raw["target_pos"])
    valid_pl = {f.name for f in fields(PlannerConfig)}
    pl_cfg = PlannerConfig(**{k: v for k, v in pl_raw.items() if k in valid_pl})

    return wm_cfg, pl_cfg, raw