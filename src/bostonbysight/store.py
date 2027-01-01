"""Keeps what the search needs: each photo's place, date, author and vector. Not the photos themselves."""

import sqlite3
import time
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
create table if not exists other_vectors (
  model text not null, photo_id text not null, vector blob not null,
  primary key (model, photo_id)
);
create table if not exists about (key text primary key, value text not null);
create table if not exists lists (area text primary key, made_at real not null);
create table if not exists waiting (
  id text primary key, area text not null, lng real not null, lat real not null,
  captured_at integer not null, heading real not null, creator text not null
);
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
        """Vectors from different models can't be compared, so the photos table only ever holds the main model's."""
        main = self.main_model()
        if main and main != name and self.has_photos():
            raise ValueError(f"This data was made with {main}, not {name}. Use another --data file for {name}.")
        with self._db:
            self._db.execute("insert or replace into about values ('model', ?)", (name,))

    def main_model(self) -> str | None:
        row = self._db.execute("select value from about where key = 'model'").fetchone()
        return row[0] if row else None

    def has_photos(self) -> bool:
        return self._db.execute("select 1 from photos limit 1").fetchone() is not None

    def ids(self) -> set[str]:
        return {row[0] for row in self._db.execute("select id from photos")}

    def add(self, area: str, photos: Iterable[Photo], vectors: np.ndarray) -> None:
        rows = [
            (p.id, area, p.lng, p.lat, p.captured_at, p.heading, p.creator, vector.astype(np.float16).tobytes())
            for p, vector in zip(photos, vectors, strict=True)
        ]
        with self._db:
            self._db.executemany("insert or replace into photos values (?, ?, ?, ?, ?, ?, ?, ?)", rows)
            self._db.executemany("delete from waiting where id = ?", [row[:1] for row in rows])

    def save_list(self, area: str, photos: Iterable[Photo]) -> None:
        """Remembers which photos an area still needs. A photo that is here, or waits for another area, stays there."""
        have = self.ids()
        rows = [(p.id, area, p.lng, p.lat, p.captured_at, p.heading, p.creator) for p in photos if p.id not in have]
        with self._db:
            self._db.execute("delete from waiting where area = ?", (area,))
            self._db.executemany("insert or ignore into waiting values (?, ?, ?, ?, ?, ?, ?)", rows)
            self._db.execute("insert or replace into lists values (?, ?)", (area, time.time()))

    def waiting(self, area: str) -> list[Photo]:
        """In the order they were listed."""
        rows = self._db.execute(
            "select id, lng, lat, captured_at, heading, creator from waiting where area = ? order by rowid", (area,)
        )
        return [Photo(*row[:5], is_pano=False, creator=row[5]) for row in rows]

    def counts(self) -> dict[str, int]:
        """How many photos each area has."""
        return dict(self._db.execute("select area, count(*) from photos group by area"))

    def to_go(self, days: float | None = None) -> dict[str, int]:
        """How many photos each listed area still needs. With days, only areas listed that recently."""
        since = 0 if days is None else time.time() - days * 86_400
        query = "select area, (select count(*) from waiting where area = lists.area) from lists where made_at >= ?"
        return dict(self._db.execute(query, (since,)))

    def load(self) -> tuple[list[dict], np.ndarray]:
        """All photos, and their vectors as one matrix with a row for each photo."""
        rows = self._db.execute("select id, area, lng, lat, captured_at, heading, creator, vector from photos").fetchall()
        names = ("id", "area", "lng", "lat", "captured_at", "heading", "creator")
        photos = [dict(zip(names, row, strict=False)) for row in rows]
        if not rows:
            return photos, np.zeros((0, 0), np.float32)
        return photos, np.stack([np.frombuffer(row[-1], np.float16) for row in rows]).astype(np.float32)

    def other_ids(self, model: str) -> set[str]:
        return {row[0] for row in self._db.execute("select photo_id from other_vectors where model = ?", (model,))}

    def add_other(self, model: str, ids: Iterable[str], vectors: np.ndarray) -> None:
        """Saves a second model's vectors beside the main ones, for photos that are already here."""
        rows = [(model, id, vector.astype(np.float16).tobytes()) for id, vector in zip(ids, vectors, strict=True)]
        with self._db:
            self._db.executemany("insert or replace into other_vectors values (?, ?, ?)", rows)

    def other_vectors(self, model: str) -> dict[str, np.ndarray]:
        rows = self._db.execute("select photo_id, vector from other_vectors where model = ?", (model,))
        return {id: np.frombuffer(vector, np.float16).astype(np.float32) for id, vector in rows}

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
