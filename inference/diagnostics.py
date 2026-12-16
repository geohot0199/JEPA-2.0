from pathlib import Path
import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf

# Checkpoint configs are untrusted input: a tampered config.json could name an
# arbitrary callable as a Hydra _target_ (e.g. os.system) and achieve code
# execution at instantiate time. Only allow the module roots that Fast-JEPA
# checkpoints legitimately reference.
ALLOWED_TARGET_PREFIXES = (
    "hybrid_jepa.",
    "jepa.",
    "fast_world_model.",
    "module.",
    "sdpa_policy.",
    "vendor.",
    "graph_modules.",
    "search_core.",
    "search_solver.",
    "graph_solver.",
    "history_policy.",
    "stable_pretraining.",
    "torch.nn.",
)


def _validate_targets(node, path="$"):
    """Recursively reject unexpected Hydra _target_ values in a config tree."""
    if isinstance(node, dict):
        for key, value in node.items():
            if key == "_target_":
                if not isinstance(value, str) or not value.startswith(
                    ALLOWED_TARGET_PREFIXES
                ):
                    raise ValueError(
                        f"Refusing to instantiate disallowed _target_ {value!r} "
                        f"at {path}: checkpoint config is not a Fast-JEPA model"
                    )
            else:
                _validate_targets(value, f"{path}.{key}")
    elif isinstance(node, (list, tuple)):
        for index, item in enumerate(node):
            _validate_targets(item, f"{path}[{index}]")


def load(path):
    path=Path(path)
    cfg=OmegaConf.load(path.parent/'config.json')
    if cfg.get('world_model_type') != 'fast' or cfg.get('_target_') != 'hybrid_jepa.JEPA':
        raise ValueError('Only Fast-JEPA checkpoints are supported')
    config_tree = OmegaConf.to_container(cfg, resolve=False)
    _validate_targets(config_tree)
    model=instantiate(cfg)
    # weights_only=True blocks arbitrary code execution when unpickling a
    # tampered checkpoint; only plain tensor state_dicts are accepted.
    model.load_state_dict(torch.load(path,map_location='cpu',weights_only=True),strict=True)
    return model.cuda().eval()
