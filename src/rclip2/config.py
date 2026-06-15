# general configuration parameters

import os
import sys
import argparse
import textwrap

from typing import List
from pathlib import Path
from dataclasses import dataclass

_config = None

USE_ONNX_RUNTIME_ON_MACOS_ENV_VAR = "RCLIP_USE_ONNX_ON_MACOS"
HF_REPO_ID = "yurijmikhalevich/rclip-models"
DEFAULT_TERMINAL_TEXT_WIDTH = 80
IMAGE_SIZE = 256


###########################################################################
### argument parser
###########################################################################

def positive_int_arg_type(arg: str) -> int:
    arg_int = int(arg)
    if arg_int < 1:
        raise argparse.ArgumentTypeError("should be >0")
    return arg_int

def get_terminal_text_width() -> int:
    try:
        computed_width = min(DEFAULT_TERMINAL_TEXT_WIDTH, os.get_terminal_size().columns - 2)
        if computed_width < 20:
            return DEFAULT_TERMINAL_TEXT_WIDTH
        return computed_width
    except OSError:
        return DEFAULT_TERMINAL_TEXT_WIDTH

class HelpFormatter(argparse.RawDescriptionHelpFormatter):
    def __init__(self, prog: str, indent_increment: int = 2, max_help_position: int = 24) -> None:
        text_width = get_terminal_text_width()
        super().__init__(prog, indent_increment, max_help_position, width=text_width)

def get_arg_parser() -> argparse.ArgumentParser:
    text_width = get_terminal_text_width()
    wrap = lambda txt: textwrap.fill(txt, initial_indent="  ", subsequent_indent="    ", width=text_width)
    parser = argparse.ArgumentParser(
        formatter_class=HelpFormatter,
        prefix_chars="-+",
        description="rclip is a semantic photo search tool for the command line",
        epilog="hints:\n"
        + wrap('- relative file path should be prefixed with ./, e.g. "./cat.jpg", not "cat.jpg"')
        + "\n"
        + wrap('- any query can be prefixed with a multiplier, e.g. "2:cat", "0.5:./cat-sleeps-on-a-chair.jpg";'
               " adding a multiplier is especially useful when combining image and text queries because"
               " image queries are usually weighted more than text ones")
    )

    version_str = f"v0.0.1"
    parser.add_argument("--version", "-v", action="version", version=version_str, help=f'prints "{version_str}"')
    parser.add_argument("--force", action="store_true", help="force re-index")
    parser.add_argument("query", help="a text query or a path/URL to an image file")
    parser.add_argument(
        "--add",
        "-a",
        "+",
        metavar="QUERY",
        action="append",
        default=[],
        help='a text query or a path/URL to an image file to add to the "original" query, can be used multiple times',
    )
    parser.add_argument(
        "--subtract",
        "--sub",
        "-s",
        "-",
        metavar="QUERY",
        action="append",
        default=[],
        help='a text query or a path/URL to an image file to subtract from the "original" query,'
        " can be used multiple times",
    )
    parser.add_argument(
        "--top", "-t", type=positive_int_arg_type, default=10, help="number of top results to display; default: 10"
    )
    display_mode_group = parser.add_mutually_exclusive_group()
    display_mode_group.add_argument(
        "--preview",
        "-p",
        action="store_true",
        default=False,
        help="preview results in the terminal (supported in iTerm2, Konsole 22.04+, wezterm, Mintty, mlterm)",
    )
    display_mode_group.add_argument(
        "--filepath-only",
        "-f",
        action="store_true",
        default=False,
        help="outputs only filepaths",
    )
    parser.add_argument(
        "--preview-height",
        "-H",
        metavar="PREVIEW_HEIGHT_PX",
        action="store",
        type=int,
        default=400,
        help="preview height in pixels; default: 400",
    )
    parser.add_argument(
        "--no-indexing",
        "--skip-index",
        "--skip-indexing",
        "-n",
        action="store_true",
        default=False,
        help="allows to skip updating the index if no images were added, changed, or removed",
    )
    parser.add_argument(
        "--indexing-batch-size",
        "-b",
        type=positive_int_arg_type,
        default=8,
        help="the size of the image batch used when updating the search index;"
        " larger values may improve the indexing speed a bit on some hardware but will increase RAM usage; default: 8",
    )
    parser.add_argument(
        "--exclude-dir",
        action="append",
        help="dir to exclude from search, can be used multiple times;"
        ' adding this argument overrides the default of ("@eaDir", "node_modules", ".git")',
    )
    parser.add_argument(
        "--experimental-raw-support",
        action="store_true",
        default=False,
        help="enables support for RAW images (ARW, CR2, and DNG are supported)",
    )
    return parser



###########################################################################
##### config object, depends on details from the argument parser
###########################################################################

@dataclass(frozen=True)
class Config:
    data_dir: Path
    cache_dir: Path
    force_reindex: bool = False
    use_coreml_for_index: bool = False
    hf_repo_id: str = HF_REPO_ID
    raw_support: bool = False
    excluded_dirs: frozenset[str] = frozenset({"@eaDir", "node_modules", ".git"})
    image_loading_workers: int = 2
    image_prepro_workers: int = 20
    feature_extr_workers: int = 5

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
                  raw_support   = args is not None and args.experimental_raw_support,
                  use_coreml_for_index = use_core_ml
                  )

def init_config(args) -> Config:
    global _config
    _config = build_config(args)
    return _config

def get_config() -> Config:
    assert(_config is not None)
    return _config
