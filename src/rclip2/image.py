from PIL import Image, UnidentifiedImageError
from typing import IO, cast
import os
import numpy as np
import numpy.typing as npt
import io
import rawpy

from rclip2.config import Config, IMAGE_SIZE, get_config
from rclip2.fs import getext

MAX_DOWNLOAD_SIZE_BYTES = 50_000_000
DOWNLOAD_TIMEOUT_SECONDS = 60
MEAN = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
STD = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)

# these images are always processed
IMAGE_EXT = {"jpg", "jpeg", "png", "webp", "heic", "tiff", "tif", "bmp", "gif", "jp2", "pnm", "pbm", "pgm", "ppm"}
# RAW images are processed only if there is no processed image alongside it
IMAGE_RAW_EXT = {"arw", "cr2", "dng"}

class RclipBaseImage():
    def preprocess(self) -> npt.NDArray[np.float32]:
        raise NotImplementedError()
    
class RclipImage(RclipBaseImage):
    def __init__(self, image: Image.Image):
        self.image = image

    def preprocess(self) -> npt.NDArray[np.float32]:
        """Preprocess one PIL image into a float32 array of shape [3, 256, 256]."""
        image = self.image.convert("RGB")

        # Resize shortest side to 256. PIL.Image.resize expects (width, height).
        width, height = image.size
        if width < height:
            resized_width = IMAGE_SIZE
            resized_height = int(height * IMAGE_SIZE / width)
        else:
            resized_height = IMAGE_SIZE
            resized_width = int(width * IMAGE_SIZE / height)
        image = image.resize((resized_width, resized_height), Image.Resampling.BICUBIC)

        # Center crop 256x256
        width, height = image.size
        left = round((width - IMAGE_SIZE) / 2.0)
        top = round((height - IMAGE_SIZE) / 2.0)
        image = image.crop((left, top, left + IMAGE_SIZE, top + IMAGE_SIZE))

        # To float32 [0, 1], shape [H, W, 3]
        pixel_array = np.array(image, dtype=np.float32) / 255.0

        # Normalize
        pixel_array = (pixel_array - MEAN) / STD

        # HWC → CHW
        pixel_array = pixel_array.transpose(2, 0, 1)
        return pixel_array

class RclipRawImage(RclipImage):
    def __init__(self, image: rawpy.RawPy):
        self.raw = image
        self.image: RclipImage | None = None

    def preprocess(self) -> npt.NDArray[np.float32]:
        # The embedded JPEG preview is usually large enough for the 256px model
        # input and far cheaper to decode than demosaicing the whole sensor.
        # Fall back to postprocess otherwise.
        try:
            thumb = self.raw.extract_thumb()
            # rawpy re-exports these from its compiled extension via
            # globals().update, so ty can't see them.
            if thumb.format == rawpy.ThumbFormat.JPEG:  # ty: ignore[unresolved-attribute]
                image = Image.open(io.BytesIO(thumb.data))
                if min(image.size) >= IMAGE_SIZE:
                    self.image = RclipImage(image)
        except rawpy.LibRawNoThumbnailError:  # ty: ignore[unresolved-attribute]
            pass
        if self.image is None:
            # raw postprocessing is post-loading, this is different from the 
            # numpy-preprocessing which is scale and crop
            rgb = self.raw.postprocess(half_size=True)
            self.image = RclipImage(Image.fromarray(np.array(rgb)))

        # not sure if we need to save the selected/preprocessed image
        return self.image.preprocess()

class ImageLoader():
    def __init__(self, cfg: Config):
        self._cfg = cfg

        from PIL import ImageFile
        from pillow_heif import register_heif_opener

        setattr(ImageFile, "LOAD_TRUNCATED_IMAGES", True)
        register_heif_opener()

    def download_image(self, url: str) -> RclipBaseImage:
        # done in this class to ensur e image loading has been initialized
        import requests

        headers = {"User-agent": "rclip2 - (https://github.com/rolfrander/rclip2)"}
        check_size = requests.request("HEAD", url, headers=headers, timeout=60)
        if length := check_size.headers.get("Content-Length"):
            if int(length) > MAX_DOWNLOAD_SIZE_BYTES:
                raise ValueError(f"Avoiding download of large ({length} byte) file.")
        image_data = requests.get(url, headers=headers, stream=True, timeout=DOWNLOAD_TIMEOUT_SECONDS).raw
        return RclipImage(Image.open(cast(IO[bytes], image_data)))

    def load_image(self, url: str) -> RclipBaseImage:
        """url refers to a local file, it may start with file://"""
        path = str.removeprefix(url, "file://")
        try:
            file_ext = getext(path)
            if file_ext in IMAGE_RAW_EXT:
                return self.load_raw_image_file(path)
            else:
                return RclipImage(Image.open(path))
        except UnidentifiedImageError as e:
            # by default the filename on the UnidentifiedImageError is None
            e.filename = path
            raise e

    def load_raw_image_file(self, path: str) -> RclipRawImage:
        return RclipRawImage(rawpy.imread(path))

_image_loader = None
def get_image_loader() -> ImageLoader:
    global _image_loader
    cfg = get_config()
    if _image_loader is None:
        _image_loader = ImageLoader(cfg)
    return _image_loader