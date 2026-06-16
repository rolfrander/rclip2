# rclip2 - semantic photo search for the command line

This is based on the work by Yurij Mikhalevich in
(rclip)[https://github.com/yurijmikhalevich/rclip],
but re-written in a more object-oriented design for easier scalability to larger hardware.

If you want the tool to index and search your own photo-library, you should really use the original. If you want to build on this code to make your own tools, my version might be easier to extend or re-use.

The purpose of this work is to try to get as much performance as possible from a 32 core/64 thread AMD threadripper. Additionally, it is a nice excercise in object oriented programming.

This is a work in progress and not debugged!

## short introduction

The tool works by first creating an index of images mapping to feature-vectors created with a [CLIP-model](https://en.wikipedia.org/wiki/Contrastive_Language%E2%80%93Image_Pre-training). A query is then executed by creating a feature vector for a query and comparing this to the feature vector of each image in the index.

## first attempt, threads (tag: THREADS)

The indexing has 5 steps:

* list images in directories recursively
* load image from disk
* preprocess (scale and crop to 256 x 256 pixels and store as a "numpy"-array)
* compute features using CLIP
* store results in DB

The first idea was to let each of these steps run in a number of threads, as a thread pool, working on an `IndexingImage`-object encapsulating the state as it moved through the process. Each step would be a kind of thread pool, reading objects from an input-queue, performing one step of the process, and sending the object "down the pipe" through an output-queue. 

```mermaid

graph LR
  DirectoryLister --> ListingQueue
  ListingQueue --> ImageLoader-1
  ListingQueue --> ImageLoader-2
  ImageLoader-1 --> LoadingQueue
  ImageLoader-2 --> LoadingQueue
  LoadingQueue  --> Preprocessor-1
  LoadingQueue  --> Preprocessor-2
  LoadingQueue  --> Preprocessor-3
  LoadingQueue  --> Preprocessor-n
  Preprocessor-1 --> PreprocessQueue
  Preprocessor-2 --> PreprocessQueue
  Preprocessor-3 --> PreprocessQueue
  Preprocessor-n --> PreprocessQueue
  PreprocessQueue  --> FeatureExtractor-1
  PreprocessQueue  --> FeatureExtractor-2
  PreprocessQueue  --> FeatureExtractor-3
  PreprocessQueue  --> FeatureExtractor-n
  FeatureExtractor-1 --> FinishedQueue
  FeatureExtractor-2 --> FinishedQueue
  FeatureExtractor-3 --> FinishedQueue
  FeatureExtractor-n --> FinishedQueue
  FinishedQueue --> Database
```

The idea was to balance the number of threads in each pool so that the output of each step would be approximately the same.

However, this doesn't work with python, because python isn't really able to run multiple threads at once. It can run another thread if one threads is waiting for IO, but at the OS-level everything is single threaded. This was abandoned.

## second attempt, multprocessing

The python-module `multiprocessing` overcomes this limitation by enabling the program to run separate OS-processes instead of python-threads. However, this makes it difficult to use the same design: processes (by design) has no shared memory unless it is explicitly reserved using OS-calls and managed by the code, which means low-level memory management. Having separate processes with different tasks passing large chunks of data between them is difficult, error-prone and probably not efficient.

The alternative approach will be to make all processes do exactly the same, and have them perform all the steps working on images: loading, preprocessing, feature extraction.

This will be coordinated by the controlling process which will do directory listing at the start and database updates at the end. The database updates could be done distributed as well, but SQLite doesn't really scale well across processes, even though it is supported. This is due to the architecture of SQLite, there is no central scheduling of requests, so you end up with lock contention.

This means that the revised design is something like this:

```mermaid

graph LR
  DirectoryLister --> ListingQueue
  ListingQueue --> ImageLoader-1
  ListingQueue --> ImageLoader-2
  ListingQueue --> ImageLoader-3
  ListingQueue --> ImageLoader-n

  subgraph process-1
    ImageLoader-1 --> Preprocessor-1
    Preprocessor-1 --> FeatureExtractor-1
  end 
  FeatureExtractor-1 --> FinishedQueue

  subgraph process-2
    ImageLoader-2 --> Preprocessor-2
    Preprocessor-2 --> FeatureExtractor-2
  end
  FeatureExtractor-2 --> FinishedQueue

  subgraph process-3
    ImageLoader-3 --> Preprocessor-3
    Preprocessor-3 --> FeatureExtractor-3
  end
  FeatureExtractor-3 --> FinishedQueue

  subgraph process-n
    ImageLoader-n --> Preprocessor-n
    Preprocessor-n --> FeatureExtractor-n
  end
  FeatureExtractor-n --> FinishedQueue
  
  FinishedQueue --> Database
```

The image-loader will be run in a separate thread, to enable python to do computations while waiting for IO (simple performance tests show that it is able to load approx 300 raw images from disk per second, but the rest is limited to 5-10 images per second in a single-threaded application). 

The `multiprocessing` package has a [`Queue`](https://docs.python.org/3/library/multiprocessing.html#multiprocessing.Queue) that works between processes.

## system design

modules and dependencies:

```mermaid

graph TD
    main --> indexer
    main --> search
    main --> visual
    main --> config
    main --> db

    indexer --> model
    indexer --> image

    search --> image
    search --> model

    model --> downloader
    model --> onlyxloader
```
This is a work in progress and not debugged!

The indexing seems to work, but it has not really been tested. No other features implemented yet.

The point of this excercise was to get better use of many cores, but it turns out that due to the "global interpreter lock" in python, this doesn't really work: I need to compile a custom python to disable the lock, or move to multiprocessing.
