# rclip2 - semantic photo search for the command line

This is based on the work by Yurij Mikhalevich in
(rclip)[https://github.com/yurijmikhalevich/rclip],
but re-written in a more object-oriented design for easier scalability to larger hardware.

If you want the tool to index and search your own photo-library, you should really use the original. If you want to build on this code to make your own tools, my version might be easier to extend or re-use.

## important

This is a work in progress and not debugged!

The indexing seems to work, but it has not really been tested. No other features implemented yet.

The point of this excercise was to get better use of many cores, but it turns out that due to the "global interpreter lock" in python, this doesn't really work: I need to compile a custom python to disable the lock, or move to multiprocessing.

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