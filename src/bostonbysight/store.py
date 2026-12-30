"""Keeps what the search needs: each photo's place, date, author and vector. Not the photos themselves."""

import sqlite3
from collections.abc import Iterable
from pathlib import Path

import numpy as np

from .mapillary import Photo

SCHEMA = """
create table if not exists photos (
  id text primary key, area text not null, lng real not null, lat real not null,
  captured_at integer not null, heading real not null, creator text not null,
  vector blob not null
);
create table if not exists about (key text primary key, value text not null);
create table if not exists labels (
  query text not null, photo_id text not null, correct integer not null,
  primary key (query, photo_id)
);
"""


class Store:
    def __init__(self, path: Path | str):
        if path != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(path, check_same_thread=False)
        self._db.executescript(SCHEMA)

    def use_model(self, name: str) -> None:
        """Vectors from different models can't be compared, so a store only ever holds one model's."""
        row = self._db.execute("select value from about where key = 'model'").fetchone()
        if row and row[0] != name:
            raise ValueError(f"This data was made with {row[0]}, not {name}. Use another --data file for {name}.")
        with self._db:
            self._db.execute("insert or ignore into about values ('model', ?)", (name,))

    def ids(self) -> set[str]:
        return {row[0] for row in self._db.execute("select id from photos")}

    def add(self, area: str, photos: Iterable[Photo], vectors: np.ndarray) -> None:
        rows = [
            (p.id, area, p.lng, p.lat, p.captured_at, p.heading, p.creator, vector.astype(np.float16).tobytes())
            for p, vector in zip(photos, vectors, strict=True)
        ]
        with self._db:
            self._db.executemany("insert or replace into photos values (?, ?, ?, ?, ?, ?, ?, ?)", rows)

    def load(self) -> tuple[list[dict], np.ndarray]:
        """All photos, and their vectors as one matrix with a row for each photo."""
        rows = self._db.execute("select id, area, lng, lat, captured_at, heading, creator, vector from photos").fetchall()
        names = ("id", "area", "lng", "lat", "captured_at", "heading", "creator")
        photos = [dict(zip(names, row, strict=False)) for row in rows]
        if not rows:
            return photos, np.zeros((0, 0), np.float32)
        return photos, np.stack([np.frombuffer(row[-1], np.float16) for row in rows]).astype(np.float32)

    def label(self, query: str, photo_id: str, correct: bool | None) -> None:
        with self._db:
            if correct is None:
                self._db.execute("delete from labels where query = ? and photo_id = ?", (query, photo_id))
            else:
                self._db.execute("insert or replace into labels values (?, ?, ?)", (query, photo_id, int(correct)))

    def labels(self) -> dict[str, dict[str, bool]]:
        found: dict[str, dict[str, bool]] = {}
        for query, photo_id, correct in self._db.execute("select query, photo_id, correct from labels"):
            found.setdefault(query, {})[photo_id] = bool(correct)
        return found
