import os.path
import sqlite3
from typing import Any, Optional, TypedDict

from rclip2.config import Config

class DbOmittable(TypedDict, total=False):
    deleted: bool

class DbNewImage(DbOmittable):
    filepath: str
    modified_at: float
    size: int
    vector: bytes

class DbImage(DbNewImage):
    id: int

def begins_with_pattern(path: str) -> str:
    # Normalize the directory prefix first so drive roots like "Y:\\" don't become "Y:\\\\%".
    if path.endswith(("/", "\\")):
        normalized_path = path
    else:
        separator = "\\" if "\\" in path and "/" not in path else os.path.sep
        normalized_path = path + separator
    escaped_path = normalized_path.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
    return escaped_path + "%"

class DB:
    VERSION = 3

    def __init__(self, cfg: Config, filename: str = "db.sqlite3"):
        self._con = sqlite3.connect(cfg.data_dir / filename)
        self._con.row_factory = sqlite3.Row
        self.ensure_tables()

    def close(self):
        self._con.commit()
        self._con.close()

    def commit(self):
        self._con.commit()

    def ensure_tables(self):
        self._con.execute("""
            CREATE TABLE IF NOT EXISTS images (
                id INTEGER PRIMARY KEY,
                deleted BOOLEAN,
                filepath TEXT NOT NULL UNIQUE,
                modified_at DATETIME NOT NULL,
                size INTEGER NOT NULL,
                vector BLOB NOT NULL,
                indexing BOOLEAN)""")
        # Query for images
        self._con.execute("CREATE UNIQUE INDEX IF NOT EXISTS existing_images ON images(filepath) WHERE deleted IS NULL")
        self._con.execute("CREATE TABLE IF NOT EXISTS db_version (version INTEGER)")
        self._con.execute("UPDATE db_version SET version=?", (self.VERSION,))
        self._con.commit()

    def upsert_image(self, image: DbNewImage, commit: bool = True):
        self._con.execute("""
            INSERT INTO images(deleted, indexing, filepath, modified_at, size, vector)
                 VALUES (:deleted, :indexing, :filepath, :modified_at, :size, :vector)
                     ON CONFLICT(filepath)
                     DO UPDATE SET deleted=:deleted, indexing=:indexing, modified_at=:modified_at,
                                   size=:size, vector=:vector""",
            {"deleted": None, "indexing": None, **image})
        if commit:
            self._con.commit()

    def remove_indexing_flag_from_all_images(self, commit: bool = True):
        self._con.execute("UPDATE images SET indexing = NULL")
        if commit:
            self._con.commit()

    def flag_images_in_a_dir_as_indexing(self, path: str, commit: bool = True):
        self._con.execute("UPDATE images SET indexing = 1 WHERE filepath LIKE ? ESCAPE '\\'",
                          [begins_with_pattern(path)])
        if commit:
            self._con.commit()

    def flag_indexing_images_in_a_dir_as_deleted(self, path: str):
        self._con.execute(
            """UPDATE images 
                  SET deleted = 1, indexing = NULL 
                WHERE filepath LIKE ? ESCAPE '\\' 
                  AND indexing = 1""",
            [begins_with_pattern(path)])
        self._con.commit()

    def remove_indexing_flag(self, filepath: str, commit: bool = True):
        self._con.execute("UPDATE images SET indexing = NULL WHERE filepath = ?", (filepath,))
        if commit:
            self._con.commit()

    def get_image(self, **kwargs: Any) -> Optional[DbImage]:
        query = " AND ".join(f"{key}=:{key}" for key in kwargs)
        cur = self._con.execute(f"SELECT * FROM images WHERE {query} LIMIT 1", kwargs)
        return cur.fetchone()

    def get_image_vectors_by_dir_path(self, path: str) -> sqlite3.Cursor:
        return self._con.execute("""SELECT filepath, vector 
                                      FROM images
                                     WHERE filepath LIKE ? ESCAPE '\\'
                                       AND deleted IS NULL""",
                                [begins_with_pattern(path)])
