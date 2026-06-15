import os
import shutil

from typing import Any, List, Optional, Tuple
from PIL import Image

import numpy as np
import numpy.typing as npt

from rclip2.downloader import ModelDownloader, HfDownloader
from rclip2.config import Config, IMAGE_SIZE
from rclip2.utils.onyxloader import import_onnxruntime
from rclip2.tokenizer import SimpleTokenizer

# the FeatureVector represents the features of one object in one dimension
FeatureVector = npt.NDArray[np.float32]
# the ArrayOfFeatures represents the features of a set of objects, where the first dimension
# represents each object and the second is the FeatureVector of each object
ArrayOfFeatures = npt.NDArray[np.float32]

VECTOR_SIZE = 512
COREML_VISUAL_BATCH_SIZE = 8

class Session:
    def __init__(self, dl: HfDownloader):
        self._dl = dl

    def run(self, batch: npt.NDArray[np.generic]) -> ArrayOfFeatures:
        raise NotImplementedError("must be implemented in subclass")
    
class OnnxSession(Session):
    def __init__(self, dl: HfDownloader):
        super().__init__(dl)
        self._session: Any = None

    def load(self) -> Any:
        ort = import_onnxruntime()
        session_options = ort.SessionOptions()
        sched_getaffinity = getattr(os, "sched_getaffinity", None)
        if sched_getaffinity is not None:
            try:
                session_options.intra_op_num_threads = max(1, len(sched_getaffinity(0)))
            except OSError:
                session_options.intra_op_num_threads = max(1, os.cpu_count() or 1)
        else:
            session_options.intra_op_num_threads = max(1, os.cpu_count() or 1)

        return ort.InferenceSession(self._dl.download(), sess_options=session_options, providers=["CPUExecutionProvider"])

    def run(self, batch: npt.NDArray[np.generic]) -> ArrayOfFeatures:
        if self._session is None:
            self._session = self.load()
        input_type = self._session.get_inputs()[0].type
        if input_type == "tensor(float16)":
            batch = batch.astype(np.float16)
        (features,) = self._session.run(None, {"input": batch})
        features_array = np.asarray(features, dtype=np.float32)
        features_norm  = np.linalg.norm(features_array, axis=-1, keepdims=True)
        return features_array / features_norm
    
class CoreMLSession(Session):
    def __init__(self, dl: HfDownloader, batch_size: int = COREML_VISUAL_BATCH_SIZE):
        import coremltools as ct
        super().__init__(dl)
        self.batch_size = batch_size
        self._session: ct.models.CompiledMLModel | None = None

    def compile(self, force=False):
        import coremltools as ct
        from coremltools.models import utils as coreml_utils
        
        package_path = self._dl.download()
        compiled_path = os.path.splitext(package_path)[0] + ".mlmodelc"
        if os.path.isdir(compiled_path) and not force:
            return compiled_path
        
        shutil.rmtree(compiled_path)
        return coreml_utils.compile_model(package_path, compiled_path)

    def load(self): # -> ct.models.CompiledMLModel:
        import coremltools as ct
        try:
            compiled_path = self.compile()
            return ct.models.CompiledMLModel(compiled_path, compute_units=ct.ComputeUnit.ALL)
        except Exception:
            # exception from CompiledMLModel.__init__, retry but this time force recompile
            compiled_path = self.compile(force=True)
            return ct.models.CompiledMLModel(compiled_path, compute_units=ct.ComputeUnit.ALL)

    def run(self, batch: npt.NDArray[np.generic]) -> ArrayOfFeatures:
        # todo: more specialized input type
        if self._session is None:
            self._session = self.load()
        outputs: list[npt.NDArray[np.float32]] = []
        for start in range(0, batch.shape[0], self.batch_size):
            chunk = batch[start : start + self.batch_size]
            actual_size = chunk.shape[0]
            if actual_size < self.batch_size:
                chunk = np.concatenate([chunk, np.repeat(chunk[-1:], self.batch_size - actual_size, axis=0)], axis=0)
            result = self._session.predict({"input": chunk})
            outputs.append(np.array(result["output"], dtype=np.float32)[:actual_size])
        return np.concatenate(outputs, axis=0)        

class TokenizerSession():
    def __init__(self, dl: HfDownloader):
        self._dl = dl
        self._tokenizer: SimpleTokenizer | None = None
        # don't know why 77
        self.context_length = 77

    def load(self) -> SimpleTokenizer:
        return SimpleTokenizer(self._dl.download())

    def run(self, texts: List[str]) -> npt.NDArray[np.int64]:
        if self._tokenizer is None:
            self._tokenizer = self.load()

        all_tokens = [self._tokenizer.encode(text) for text in texts]
        result = np.zeros((len(all_tokens), self.context_length), dtype=np.int64)

        for row_index, tokens in enumerate(all_tokens):
            if len(tokens) > self.context_length:
                tokens = tokens[:self.context_length]
                tokens[-1] = self._tokenizer.eot_token
            result[row_index, : len(tokens)] = tokens

        return result

class Model:
    """Encapsulating the CLIP-model. The main functions are features_* which computes feature-vectors
    for different use-cases, and compare_features which compares queries to the features of a list of
    elements, returning a list sorted by similarity."""

    def __init__(self, cfg: Config):
        self._cfg = cfg
        self._dl = ModelDownloader(self._cfg)
        # download happens on demand, this just sets up the session-objects
        self.session_text   = OnnxSession(self._dl.text_model_downloader())
        self.session_visual = OnnxSession(self._dl.visual_onnx_downloader())
        if self._cfg.use_coreml_for_index:
            self.session_index = CoreMLSession(self._dl.visual_index_model_downloader())
        else:
            self.session_index = self.session_visual
        self.tokenizer = TokenizerSession(self._dl.vocab_downloader())

    def load_models(self):
        """ensure all models are loaded and initialized"""
        # maybe move this logic from downloader to here
        self._dl.download_all()

    def features_text(self, text: List[str]) -> ArrayOfFeatures:
        """computes feature-vectors for a list of texts"""
        tokens = self.tokenizer.run(text)
        return self.session_text.run(tokens)

    def features_images(self, images: List[npt.NDArray[np.float32]]) -> ArrayOfFeatures:
        """computes feature-vectors for a list of preprocessed images. Returns a 2-dimensional array where the first dimension represents different images"""
        batch = np.stack(images)
        return self.session_visual.run(batch)

    def features_images_idx(self, images: List[npt.NDArray[np.float32]]) -> ArrayOfFeatures:
        """computes feature-vectors for a list of preprocessed images for indexing. Returns a 2-dimensional array."""
        batch = np.stack(images)
        return self.session_index.run(batch)
