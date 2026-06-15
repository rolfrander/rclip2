import os
import threading
from queue import Queue
from typing import List
from tqdm import tqdm

import numpy as np
import numpy.typing as npt

from rclip2.model import Model, COREML_VISUAL_BATCH_SIZE
from rclip2.image import RclipBaseImage, ImageLoader, get_image_loader, IMAGE_RAW_EXT, IMAGE_EXT
from rclip2.config import Config, get_config
from rclip2.fs import walk, getext
from rclip2.db import DB, DbNewImage

class IndexingImage():
    """A wrapper around an image to be indexed. The IndexingImage goes through several states with transitions:
    load, preprocess, compute_features. These steps are done in separate threads, this object just
    carries state between the threads."""

    def __init__(self, d_entry: os.DirEntry[str]):
        self.fullname = d_entry.path
        (name_noext,extension) = os.path.splitext(self.fullname)
        extension = extension[1:]
        self.name_noext = name_noext
        self.ext = extension[1:].lower()
        self.is_raw = self.ext in IMAGE_RAW_EXT
        self.image: RclipBaseImage | None = None
        self.features: npt.NDArray[np.float32] | None = None
        self.prepared_image: npt.NDArray[np.float32] | None = None
        self.stat: os.stat_result | None = None
        self.ignored = False
        try:
            self.stat = d_entry.stat()
        except Exception:
            pass

    def set_ignore(self):
        self.ignored = True
        self.image = None
        self.prepared_image = None

    def change_from_db(self, db) -> bool:
        # is image in the database? Is it changed since last index?
        return False

    def db_image(self) -> DbNewImage:
       assert(self.stat is not None)
       assert(self.features is not None)
       return DbNewImage(filepath = self.fullname,
                         modified_at=self.stat.st_mtime,
                         size=self.stat.st_size,
                         vector=self.features.tobytes())

ImageQueue = Queue[IndexingImage | None]

###########################################################################
#### Classes for different worker-threads
###########################################################################

class DirectoryListerThread(threading.Thread):
  """Thread class for listing files in a directory and putting them in a queue for processing."""

  COUNT_FILES_UPDATE_EVERY = 10
  def __init__(self, 
               cfg: Config,
               directory: str,
               pbar,
               file_queue: Queue):
    super().__init__()
    self.directory = directory

    self.excluded_dirs: frozenset[str] = cfg.excluded_dirs
    
    if cfg.raw_support:
        self.supported_image_ext: frozenset[str] = frozenset(IMAGE_EXT | IMAGE_RAW_EXT)
    else:
        self.supported_image_ext: frozenset[str] = frozenset(IMAGE_EXT)
    
    self.file_queue = file_queue
    self.pbar = pbar

  def has_processed_image(self, basename) -> bool:
    """Check if there is a processed image alongside the raw one; doesn't support mixed-case extensions,
    e.g. it won't detect the .JpG image, but will detect .jpg or .JPG"""

    # todo: wonder if this would be more efficient with a glob and a loop without touching os
    for ext in IMAGE_EXT:
      if os.path.isfile(basename + "." + ext):
        return True
      if os.path.isfile(basename + "." + ext.upper()):
        return True
    return False

  def run(self):
    #print(f"{self.__class__.__name__}: starting")
    count = 0
    
    for entry in walk(self.directory, self.excluded_dirs, self.supported_image_ext):
      filepath = entry.path
      #print("DirectoryListerThread: ${filepath}")
      (basename,extension) = os.path.splitext(filepath)
      extension = extension[1:].lower()

      if extension in IMAGE_RAW_EXT and self.has_processed_image(basename):
        continue
      # todo: set ignored to True if image already exists in db
      self.file_queue.put(IndexingImage(entry))
      count += 1

      if count % self.COUNT_FILES_UPDATE_EVERY == 0:
        self.pbar.total = count
        self.pbar.refresh()
    
    self.pbar.total = count
    self.pbar.refresh()

class Pipeline(threading.Thread):
    def __init__(self, input_queue: ImageQueue, output_queue: ImageQueue | None):
        super().__init__()
        self.input_queue = input_queue
        self.output_queue = output_queue

    def process_function(self, img: IndexingImage) -> IndexingImage | None:
        raise NotImplementedError("process_function must be implemented by subclasses")

    def run(self):
        #print(f"{self.__class__.__name__}: starting")
        img = self.input_queue.get()
        while img is not None:
            try:
                #print(f"{self.__class__.__name__}: {img.fullname} ignored={img.ignored}")
                processed_entry = self.process_function(img)
                if(processed_entry is not None):
                    if(self.output_queue is None):
                        print("warning: output_queue is None, but process_function returned a non-None value; this value will be discarded")
                    else:
                        self.output_queue.put(processed_entry)
            except Exception as ex:
                print(f"error processing image {img.fullname} in {self.__class__.__name__}:", ex)
                img.set_ignore()
                if(self.output_queue is not None):
                    self.output_queue.put(img)

            # fetch object for next iteration
            img = self.input_queue.get()
        
        # put the None back on queue to notify any other threads listening to the same queue
        self.input_queue.put(None)


class ImageLoaderThread(Pipeline):
  def __init__(self, input_queue: ImageQueue, output_queue: ImageQueue):
    """both input and output is a queue of ImageFile, but the output queue also includes the loaded image"""
    super().__init__(input_queue, output_queue)
    self.loader = get_image_loader()

  def process_function(self, img: IndexingImage) -> IndexingImage:
    img.image = self.loader.load_image(img.fullname)
    return img


class ImagePreprocessorThread(Pipeline):
  def __init__(self, input_queue: ImageQueue, output_queue: ImageQueue):
    """both input and output is a queue of ImageFile, the input contains the full image, the output contains a scaled and cropped image as a NDArray"""
    super().__init__(input_queue, output_queue)

  def process_function(self, img: IndexingImage) -> IndexingImage:
    assert(img.image is not None)
    img.prepared_image = img.image.preprocess()
    return img

class FeatureExtractorThread(Pipeline):
  def __init__(self, input_queue: ImageQueue, output_queue: ImageQueue):
    """input is a queue of ImageFile with preprocessed image, output is a queue of PathMetaVector (filepath, metadata, feature vector)"""
    super().__init__(input_queue, output_queue)
    # separate model-instance per thread
    # if anything is shareable between threads, leave this to the Model
    # to manage
    self.model_instance = Model(get_config())
    self.batch: List[IndexingImage] = []

  def process_function(self, img: IndexingImage) -> IndexingImage | None:
    if img is not None:
        self.batch.append(img)

    if len(self.batch) >= COREML_VISUAL_BATCH_SIZE or img is None:
        # collect COREML_VISUAL_BATCH_SIZE elements
        pr_img: List[npt.NDArray[np.float32]] = []
        for i in self.batch:
            assert(i.prepared_image is not None)
            pr_img.append(i.prepared_image)
        features = self.model_instance.features_images_idx(pr_img)
        for (e,f) in zip(self.batch, features):
            e.features = f
            if self.output_queue is not None:
                self.output_queue.put(e)
        self.batch = []
    # return None because we handle the output directly above
    return None

class DatabaseUpdaterThread(Pipeline):
    def __init__(self, input_queue: ImageQueue, progress_bar:tqdm, directory: str, cfg: Config):
        """input is a queue of PathMetaVector (filepath, metadata, feature vector)"""
        super().__init__(input_queue, None)
        self._progress_bar = progress_bar
        self._directory = directory
        self._cfg = cfg

    def run(self):
        self._db = DB(self._cfg)
        self._db.remove_indexing_flag_from_all_images(commit=False)
        self._db.flag_images_in_a_dir_as_indexing(self._directory, commit=True)
        try:
            super().run()
        finally:
            self._db.flag_indexing_images_in_a_dir_as_deleted(self._directory)

    def process_function(self, img: IndexingImage) -> None:
        if img.ignored:
            self._db.remove_indexing_flag(img.fullname, commit=True)
        else:
            self._db.upsert_image(img.db_image(), commit=True)
        self._progress_bar.update()
        self._progress_bar.refresh()
        return None

def start_threads(cls: type[Pipeline], input_q: ImageQueue, output_q: ImageQueue, cnt: int):
    ret = []
    assert(cnt > 0)
    for i in range(cnt):
        t = cls(input_q, output_q)
        t.start()
        ret.append(t)
    return ret

def join_all_and_signal(thread_list, signal_q):
    for t in thread_list:
        t.join()
    signal_q.put(None)

class QueueMonitor():
    def __init__(self, q: Queue, name: str):
        self.pbar = tqdm(total=q.maxsize, desc=name)
        self.q = q

    def update(self):
        self.pbar.n = self.q.qsize()
        self.pbar.refresh()

def monitor(monitors: List[QueueMonitor], stop_event):
    import time
    while not stop_event.is_set():
        for m in monitors:
            m.update()
        time.sleep(1)

def index(path: str, m: Model, cfg: Config):

    # needs to experiment with the queue sizes. The reason for limiting
    # queues is that they will help prioritize between different threads
    # if one step is producing output much faster than the next can consume,
    # it should wait
    listing_queue  = Queue(maxsize=2000)
    # if we load images from disk faster than we can process them, we will use a lot of
    # memory unneccessary
    loading_queue  = Queue(maxsize=10)
    # workers * batch_size is the amout of images the feature-extracting-threads can handle
    # in one batch combined, if there is more than double this in the queue, we need to back
    # off
    prepro_queue   = Queue(maxsize=cfg.feature_extr_workers*COREML_VISUAL_BATCH_SIZE*2)
    finished_queue = Queue(maxsize=100)


    stop_event = threading.Event()
    q_mon = [QueueMonitor(listing_queue, "listing"),
            QueueMonitor(loading_queue, "loading"),
            QueueMonitor(prepro_queue, "prepro"),
            QueueMonitor(finished_queue, "finished")]
    monitor_thread = threading.Thread(target = monitor, args=(q_mon, stop_event), daemon=True)

    with tqdm(total=2, unit="images") as pbar:

        monitor_thread.start()

        directory_lister = DirectoryListerThread(cfg, path, pbar, listing_queue)
        directory_lister.start()

        image_loaders       = start_threads(ImageLoaderThread,       listing_queue, loading_queue,  cfg.image_loading_workers)
        image_preprocessors = start_threads(ImagePreprocessorThread, loading_queue, prepro_queue,   cfg.image_prepro_workers)
        feature_extractors  = start_threads(FeatureExtractorThread,  prepro_queue,  finished_queue, cfg.feature_extr_workers)

        # take care here, the db-object is probably not thread safe, can't touch this
        # before the thread stops
        database_thread = DatabaseUpdaterThread(finished_queue, pbar, path, cfg)
        database_thread.start()

        join_all_and_signal([directory_lister], listing_queue)
        join_all_and_signal(image_loaders, loading_queue)
        join_all_and_signal(image_preprocessors, prepro_queue)
        join_all_and_signal(feature_extractors, finished_queue)

        database_thread.join()
        stop_event.set()
        monitor_thread.join()

if __name__ == "__main__":
    from rclip2.config import init_config, get_arg_parser
    arg_parser = get_arg_parser()
    cfg = init_config(arg_parser.parse_args())
    m = Model(cfg)
    index(os.curdir, m, cfg)

