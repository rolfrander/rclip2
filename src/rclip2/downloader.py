import logging
import os
import huggingface_hub as hf
from huggingface_hub.hf_api import HfApi
from tqdm import tqdm
from typing import List

from rclip2.config import get_config

logging.getLogger("huggingface_hub").setLevel(logging.WARNING)

HF_REPO_ID = "yurijmikhalevich/rclip-models"
MODEL_SUBDIR = "ViT-B-32-256-datacomp_s34b_b86k"
VISUAL_ONNX = "visual.onnx"
TEXTUAL_ONNX = "textual.onnx"
VISUAL_COREML = "visual.mlpackage"
TOKENIZER_SUBDIR= "tokenizer"
TOKENIZER_VOCAB = "bpe_simple_vocab_16e6.txt.gz"

class AggregatedProgressBar(tqdm):
    """Pass as ``tqdm_class`` to HF download functions.

    Byte-level ``update()`` calls are forwarded to the class-level
    ``shared_bar``; everything else (file-count bars from ``thread_map``,
    ``total`` adjustments) is silently consumed.

    Set ``shared_bar`` to a visible ``tqdm`` instance before use.
    """

    shared_bar: tqdm | None = None

    def __init__(self, *args: object, **kwargs: object):
        self._is_bytes = kwargs.get("unit") == "B"
        kwargs["disable"] = True
        super().__init__(*args, **kwargs)  # type: ignore[arg-type]  # proxying tqdm's complex constructor

    def update(self, n: float | None = 1) -> bool | None:
        updated = super().update(n)
        if self._is_bytes and self.shared_bar is not None:
            self.shared_bar.update(n)
        return updated

class Downloader():
    def __init__(self, relative_location: str, subdir: str = MODEL_SUBDIR, add_wildcard: bool = False):
        self.location = f"{subdir}/{relative_location}"
        if add_wildcard:
            # not sure if this is needed, but this matches the original code. Used in download_all
            self.location += "/"
        self.add_wildcard = add_wildcard
        self.cfg = get_config()

    def download(self, tqdm_class: type | None = None) -> str:
        raise NotImplementedError("please use a subclass")

class SnapshotDownloader(Downloader):
    def download(self, tqdm_class: type | None = None) -> str:
        pattern = self.location
        if self.add_wildcard:
            pattern += "**"
        root = hf.snapshot_download(
            repo_id        = HF_REPO_ID, 
            allow_patterns = pattern,
            cache_dir      = self.cfg.cache_dir,
            local_dir      = self.cfg.data_dir,
            tqdm_class     = tqdm_class)
        return os.path.join(root, MODEL_SUBDIR, self.location)

class HfhubDownloader(Downloader):
    def download(self, tqdm_class: type | None = None) -> str:
        root = hf.hf_hub_download(
            repo_id    = HF_REPO_ID,
            filename   = self.location,
            cache_dir  = self.cfg.cache_dir,
            local_dir  = self.cfg.data_dir,
            tqdm_class = tqdm_class)
        return os.path.join(root, MODEL_SUBDIR, self.location)

def get_visual_query_model() -> str:
    return SnapshotDownloader(VISUAL_ONNX).download()

def get_text_model(tqdm_class: type) -> str:
    return SnapshotDownloader(TEXTUAL_ONNX).download()

def get_vocab(tqdm_class: type) -> str:
    return HfhubDownloader(TOKENIZER_VOCAB, subdir=TOKENIZER_SUBDIR).download()

# todo must also be compiled, but not here
def get_visual_index_model(tqdm_class: type) -> str:
    return SnapshotDownloader(VISUAL_COREML, add_wildcard=True).download()

# this is not needed, but it is nice to give a common progress bar for all downloads
def download_all():
    downloads: List[Downloader] = []
    downloads.append(SnapshotDownloader(VISUAL_ONNX))
    downloads.append(SnapshotDownloader(TEXTUAL_ONNX))
    downloads.append(HfhubDownloader(TOKENIZER_VOCAB, subdir=TOKENIZER_SUBDIR))
    if get_config().use_coreml_for_index:
        downloads.append(SnapshotDownloader(VISUAL_COREML, add_wildcard=True))

    repo_info = HfApi().model_info(HF_REPO_ID, files_metadata=True)
    size_by_file = {repo_file.rfilename: repo_file.size or 0 for repo_file in (repo_info.siblings or [])}
    selected_prefixes = [dl.location for dl in downloads]
    total_bytes = sum(
        size for path, size in size_by_file.items() if any(path.startswith(prefix) for prefix in selected_prefixes)
    )

    with tqdm(total=total_bytes, desc="Downloading model", unit="B", unit_scale=True) as shared_bar:
        shared_bar.set_description("Downloading the model")
        try:
            AggregatedProgressBar.shared_bar = shared_bar
            for dl in downloads:
                dl.download(AggregatedProgressBar)
        finally:
            AggregatedProgressBar.shared_bar = None

if __name__ == "__main__":
    from rclip2.config import init_config
    init_config(None)
    download_all()
