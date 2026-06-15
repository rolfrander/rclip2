import re
from image import RclipBaseImage, get_image_loader
from model import Model, FeatureVector, ArrayOfFeatures, VECTOR_SIZE
from typing import List
import numpy as np

WIN_ABSOLUTE_FILE_PATH_REGEX = re.compile(r"^[a-z]:\\", re.I)


def is_http_url(path: str) -> bool:
    return path.startswith("https://") or path.startswith("http://")

def is_file_path(path: str) -> bool:
    return (
        path.startswith("/")
        or path.startswith("file://")
        or path.startswith("./")
        or WIN_ABSOLUTE_FILE_PATH_REGEX.match(path) is not None
    )


class Query():
    def __init__(self, multiplier: float):
        self.mult = multiplier

    def group(self, img_q: List[ImageQuery], txt_q: List[TextQuery]):
        """place self in the right list"""
        # visitor pattern
        raise NotImplementedError()

class ImageQuery(Query):
    def __init__(self, image: RclipBaseImage, multiplier: float = 1.0):
        super().__init__(multiplier)
        self.image = image

    def group(self, img_q: List[ImageQuery], txt_q: List[TextQuery]):
        img_q.append(self)

class TextQuery(Query):
    def __init__(self, text: str, multiplier: float = 1.0):
        super().__init__(multiplier)
        self.text = text

    def group(self, img_q: List[ImageQuery], txt_q: List[TextQuery]):
        txt_q.append(self)

def parse_query(query: str) -> tuple[float,str]:
    split_query = query.split(":", 1)
    if len(split_query) == 2:
        try:
            multiplier = float(split_query[0])
            return (multiplier, split_query[1])
        except ValueError:
            pass
    return (1.0, query)

def create_query(query: str) -> Query:
    (multiplier, querystring) = parse_query(query)
    # try to load image, if it fails, treat it as text
    try:
        image = get_image_loader().load_image(querystring)
        return ImageQuery(image, multiplier)
    except:
        return TextQuery(querystring, multiplier)

def queries_to_features(m: Model, query_strings: List[str]) -> FeatureVector:
    queries = [create_query(s) for s in query_strings]
    img_queries: List[ImageQuery] = []
    txt_queries: List[TextQuery]  = []
    for q in queries:
        q.group(img_queries, txt_queries)

    if len(img_queries) + len(txt_queries) == 0:
        return np.zeros(VECTOR_SIZE, dtype=np.float32)
    
    images = [q.image.preprocess() for q in img_queries]
    i_mult = [q.mult for q in img_queries]
    img_features = np.add.reduce(m.features_images(images) * np.array(i_mult).reshape(-1, 1))

    texts  = [q.text for q in txt_queries]
    t_mult = [q.mult for q in txt_queries]
    txt_features = np.add.reduce(m.features_text(texts) * np.array(t_mult).reshape(-1, 1))

    if img_features is None:
        return txt_features
    if txt_features is None:
        return img_features
    return txt_features + img_features

# not sure where item_features should come from, do I look it up from db here or in the caller?
def compute_similarities_to_text(m: Model, item_features: ArrayOfFeatures, positive_queries: List[str], negative_queries: List[str] ) -> List[Tuple[float, int]]:
    positive_features = queries_to_features(m, positive_queries)
    negative_features = queries_to_features(m, negative_queries)

    features = positive_features - negative_features

    similarities = features @ item_features.T
    sorted_similarities = sorted(
      zip(similarities, range(item_features.shape[0])),
      key=lambda similarity_with_index: similarity_with_index[0],
      reverse=True,
    )

    return sorted_similarities

