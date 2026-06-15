import logging
import os
import huggingface_hub as hf
from huggingface_hub.hf_api import HfApi
from tqdm import tqdm
from typing import List
from pathlib import Path
from rclip2.config import Config

logging.getLogger("huggingface_hub").setLevel(logging.WARNING)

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

#######################################################################
#### HF-interface
#######################################################################

class HfRepo():
    """encapsulates state about the huggingface-repo and methods for downloading files or models"""
    def __init__(self, repo_id: str, local_dir: Path):
        # the hf-downloader don't need a local dir, but our own logic for "do we need to download" does
        self._repo_id = repo_id
        self._repo_info = HfApi().model_info(repo_id, files_metadata=True)
        self._size_by_file = {repo_file.rfilename: repo_file.size or 0 for repo_file in (self._repo_info.siblings or [])}
        self._cache_dir = None
        self._local_dir = local_dir

    def total_file_size(self, path_prefix: str):
        return sum(size for path, size in self._size_by_file.items() if path.startswith(path_prefix))

    def set_cache_dir(self, d: Path):
        self._cache_dir = d

    def set_local_dir(self, d: Path):
        self._local_dir = d

    def local_path(self, location: str) -> str:
        return os.path.join(self._local_dir, location)

    def needs_download(self, location) -> bool:
        # the HF-downloader does this automatically, but checking manually means that we don't even
        # need to show the progress bar
        
        # download_snapshot creates a directory, download_model creates a file, let's check both
        # this might fail, but the entire check might also fail if the previous download was interrupted
        # so as a heuristic, this is probably good enough. If there is trouble, the user needs to clean 
        # up manually, or we could add --force-download which should also be passed to hf-downloader
        
        expected_path = self.local_path(location)
        if os.path.isfile(expected_path) or os.path.isdir(expected_path):
            return False
        return True

    def download_snapshot(self, pattern: str, tqdm_class: type | None = None) -> str:
        return hf.snapshot_download(
            repo_id        = self._repo_id, 
            allow_patterns = pattern,
            cache_dir      = self._cache_dir,
            local_dir      = self._local_dir,
            tqdm_class     = tqdm_class)

    def download_model(self, location: str, tqdm_class: type | None = None) -> str:
        return hf.hf_hub_download(
            repo_id    = self._repo_id,
            filename   = location,
            cache_dir  = self._cache_dir,
            local_dir  = self._local_dir,
            tqdm_class = tqdm_class)

#######################################################################
#### Class encapsulating each download
#######################################################################

class HfDownloader():
    """encapsulates a single download from hf, subclasses for different types of downloads because the parameters differs"""
    def __init__(self, repo: HfRepo, relative_location: str, subdir: str = MODEL_SUBDIR, add_wildcard: bool = False):
        self.repo = repo
        self.location = f"{subdir}/{relative_location}"
        if add_wildcard:
            # not sure if this is needed, but this matches the original code. Used in download_all
            self.location += "/"
        self.add_wildcard = add_wildcard

    def needs_download(self):
        return self.repo.needs_download(self.location)

    def size(self):
        return self.repo.total_file_size(self.location)

    def download(self, tqdm_class: type | None = None) -> str:
        raise NotImplementedError()

class SnapshotDownloader(HfDownloader):
    def download(self, tqdm_class: type | None = None) -> str:
        if self.repo.needs_download(self.location):
            pattern = self.location
            if self.add_wildcard:
                pattern += "**"
            root = self.repo.download_snapshot(pattern, tqdm_class)
            return os.path.join(root, MODEL_SUBDIR, self.location)
        else:
            return self.repo.local_path(self.location)

class HfhubDownloader(HfDownloader):
    def download(self, tqdm_class: type | None = None) -> str:
        if self.repo.needs_download(self.location):
            root = self.repo.download_model(self.location, tqdm_class)
            return os.path.join(root, MODEL_SUBDIR, self.location)
        else:
            return self.repo.local_path(self.location)
        

#######################################################################
#### Main interface to this module
#######################################################################

class ModelDownloader():
    """handling all your download needs. This is the only class from this module you need to use. Initialize
    it with a Config-object from rclip2.config."""

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.hf_repo = HfRepo(self.cfg.hf_repo_id, self.cfg.data_dir)

    def visual_onnx_downloader(self) -> HfDownloader:
        return SnapshotDownloader(self.hf_repo, VISUAL_ONNX)

    def text_model_downloader(self) -> HfDownloader:
        return SnapshotDownloader(self.hf_repo, TEXTUAL_ONNX)

    def vocab_downloader(self) -> HfDownloader:
        return HfhubDownloader(self.hf_repo, TOKENIZER_VOCAB, subdir=TOKENIZER_SUBDIR)

    # todo must also be compiled, but not here
    def visual_index_model_downloader(self) -> HfDownloader:
        return SnapshotDownloader(self.hf_repo, VISUAL_COREML, add_wildcard=True)

    # this is not needed, but it is nice to give a common progress bar for all downloads
    def download_all(self):
        downloads: List[HfDownloader] = []
        downloads.append(SnapshotDownloader(self.hf_repo, VISUAL_ONNX))
        downloads.append(SnapshotDownloader(self.hf_repo, TEXTUAL_ONNX))
        downloads.append(HfhubDownloader(self.hf_repo, TOKENIZER_VOCAB, subdir=TOKENIZER_SUBDIR))
        # maybe remove this, the test fo use_coreml does not belong in the downloader
        # maybe download_all should be moved altogether_
        if self.cfg.use_coreml_for_index:
            downloads.append(SnapshotDownloader(self.hf_repo, VISUAL_COREML, add_wildcard=True))

        downloads = [d for d in downloads if d.needs_download()]

        if len(downloads) == 0:
            return

        total_bytes = sum(b.size() for b in downloads)

        # todo: new feature: download in parallell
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
    d = ModelDownloader(init_config(None))
    d.download_all()
    print(d.text_model_downloader().download())
