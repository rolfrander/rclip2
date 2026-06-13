from typing import Any, List, Optional, Tuple

import numpy as np
import numpy.typing as npt



# the FeatureVector represents the features of one object in one dimension
FeatureVector = npt.NDArray[np.float32]
# the ArrayOfFeatures represents the features of a set of objects, where the first dimension
# represents each object and the second is the FeatureVector of each object
ArrayOfFeatures = npt.NDArray[np.float32]

class Model:
    """Encapsulating the CLIP-model. The main functions are features_* which computes feature-vectors
    for different use-cases, and compare_features which compares queries to the features of a list of
    elements, returning a list sorted by similarity."""

    def __init__(self):
        pass

    def features_text(self, text: List[str]) -> ArrayOfFeatures:
        """computes feature-vectors for a list of texts"""
        pass

    def features_images(self, images: List[Image.Image]) -> ArrayOfFeatures:
        """computes feature-vectors for a list of images. Returns a 2-dimensional array where
        the first dimension represents different images"""
        pass

    def features_images_idx(self, images: List[Image.Image]) -> ArrayOfFeatures:
        """computes feature-vectors for a list of images for indexing. Returns a 2-dimensional array."""
        pass
