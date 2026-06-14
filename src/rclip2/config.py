# general configuration parameters

import os
import sys
from pathlib import Path
from dataclasses import dataclass

_config = None

USE_ONNX_RUNTIME_ON_MACOS_ENV_VAR = "RCLIP_USE_ONNX_ON_MACOS"
HF_REPO_ID = "yurijmikhalevich/rclip-models"

@dataclass(frozen=True)
class Config:
    data_dir: Path
    cache_dir: Path
    force_reindex: bool = False
    use_coreml_for_index: bool = False
    hf_repo_id: str = HF_REPO_ID

def default_datadir():
    home = Path.home()

    if sys.platform == "win32":
        return home / "AppData/Roaming"
    elif sys.platform == "linux":
        return home / ".local/share"
    elif sys.platform == "darwin":
        return home / "Library/Application Support"
    
    raise NotImplementedError("{platform.system()} is not supported")

def safe_topath(dir: str | None) -> Path | None:
    if dir is None:
        return None
    return Path(dir)

def build_config(args):
    data_dir = safe_topath(os.getenv("RCLIP_DATADIR")) or default_datadir() / "rclip2"
    os.makedirs(data_dir, exist_ok=True)
    
    cache_dir = safe_topath(os.getenv("RCLIP_MODEL_CACHE_DIR")) or data_dir
    os.makedirs(cache_dir, exist_ok=True)

    use_core_ml = sys.platform == "darwin" and not os.getenv(USE_ONNX_RUNTIME_ON_MACOS_ENV_VAR)

    return Config(data_dir = data_dir,
                  cache_dir= cache_dir,
                  force_reindex = args is not None and args.force,
                  use_coreml_for_index = use_core_ml
                  )

def init_config(args) -> Config:
    global _config
    _config = build_config(args)
    return _config

def get_config() -> Config:
    assert(_config is not None)
    return _config