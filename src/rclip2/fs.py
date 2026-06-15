import os

def getext(filename: str) -> str:
    (name,ext) = os.path.splitext(filename)
    if ext is None:
        return ""
    else:
        return ext[1:].lower()

def walk(path: str, exclude_dirs: frozenset[str], ext: frozenset[str]):
    """Walks through a directory recursively and yields files that match the given regex"""
    dirs_to_process = [path]
    while dirs_to_process:
        dir = dirs_to_process.pop()
        with os.scandir(dir) as it:
            for entry in it:
                if entry.is_dir():
                    if not entry.name in exclude_dirs:
                        dirs_to_process.append(entry.path)
                elif entry.is_file() and getext(entry.name) in ext:
                    yield entry
