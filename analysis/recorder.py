"""Game-recording infrastructure for BalatroAI.

A Balatro game is *fully deterministic* from (seed, config, action-sequence):
the engine reconstructs every intermediate state exactly given only those
inputs. So a recording is tiny -- seed + config + the list of action dicts +
an outcome summary -- and replay is exact, but ONLY on the engine version that
produced it. Each record therefore pins the engine git commit; a replay only
reproduces on a matching engine (replay.py warns loudly on a mismatch).

Contents
--------
- ``GameRecord``          the schema (dataclass) + compact JSON (de)serialize.
- ``engine_commit()``     repo HEAD + dirty flag, stamped into every record.
- ``Recorder``           ingests finished games; keeps best-N / worst-N
                          reservoirs by a configurable key (default
                          ``(final_ante, final_score)``) with O(log N) heaps;
                          optional ``log_all`` streams every record to a
                          jsonl.gz.

Sizes (measured, best.pt greedy games, ~150 actions each):
    one record, compact JSON        ~1.5-4 KB
    one record, jsonl.gz (amortized) ~0.5-1.2 KB
    500 games, log_all jsonl.gz     ~0.4 MB
The dominant term is the action list (~5-12 bytes/action in compact JSON);
the outcome summary is a fixed ~300 bytes. See analysis/README.md.
"""

from __future__ import annotations

import gzip
import heapq
import itertools
import json
import subprocess
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator

SCHEMA_VERSION = 1

# Repo root = parent of analysis/. The engine and its Python bindings live in
# the same git repo, so the repo HEAD identifies the engine version.
_REPO_ROOT = Path(__file__).resolve().parent.parent


def engine_commit(repo_root: Path | str = _REPO_ROOT) -> str:
    """Return ``"<40-hex>"`` (repo HEAD), suffixed ``"-dirty"`` if the engine
    working tree has uncommitted changes. ``"unknown"`` if git is unavailable.

    A replay only reproduces exactly on the engine that made the record; this
    string is how replay.py detects a version mismatch. ``-dirty`` is a warning
    that the built wheel may not match any committed tree.
    """
    root = str(repo_root)
    try:
        head = subprocess.run(
            ["git", "-C", root, "rev-parse", "HEAD"],
            capture_output=True, text=True, timeout=10, check=True,
        ).stdout.strip()
    except (subprocess.SubprocessError, FileNotFoundError, OSError):
        return "unknown"
    try:
        dirty = subprocess.run(
            ["git", "-C", root, "status", "--porcelain", "engine", "engine-py"],
            capture_output=True, text=True, timeout=10, check=True,
        ).stdout.strip()
    except (subprocess.SubprocessError, FileNotFoundError, OSError):
        dirty = ""
    return f"{head}-dirty" if dirty else head


@dataclass
class GameRecord:
    """A single replayable game + its outcome summary.

    ``seed`` is the *resolved* engine seed string (``info["seed"]`` at reset),
    so replay is exact even when the game was launched from an int seed.
    ``actions`` is the exact list of action dicts passed to ``env.step``.
    """

    # --- replay inputs (everything the engine needs to reconstruct states) ---
    seed: str
    config: dict[str, Any]          # {deck, stake, unlock}
    actions: list[dict[str, Any]]   # exact action dicts, in order

    # --- outcome summary (derived; for filtering/ranking without a replay) ---
    won: bool
    final_ante: int
    final_round: int
    final_score: float              # chips in the final blind attempt
    final_dollars: int
    blinds_beaten: int
    death_cause: str                # boss/blind display name, or "win"
    n_jokers: int
    joker_keys_final: list[str]
    hand_type_counts: dict[str, int]

    # --- provenance ---
    schema_version: int = SCHEMA_VERSION
    engine_commit: str = field(default_factory=engine_commit)
    n_actions: int = 0

    def __post_init__(self) -> None:
        if not self.n_actions:
            self.n_actions = len(self.actions)

    # -- (de)serialization --------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_json(self) -> str:
        """Compact single-line JSON (no spaces) -- the on-disk form."""
        return json.dumps(self.to_dict(), separators=(",", ":"))

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "GameRecord":
        known = {f for f in cls.__dataclass_fields__}          # noqa: C416
        return cls(**{k: v for k, v in d.items() if k in known})

    @classmethod
    def from_json(cls, s: str) -> "GameRecord":
        return cls.from_dict(json.loads(s))

    def save_json(self, path: Path | str) -> None:
        Path(path).write_text(self.to_json(), encoding="utf-8")

    @classmethod
    def load_json(cls, path: Path | str) -> "GameRecord":
        return cls.from_json(Path(path).read_text(encoding="utf-8"))


# --------------------------------------------------------------------------
# jsonl.gz bulk IO (one compact record per line)
# --------------------------------------------------------------------------

def save_jsonl_gz(records: Iterable[GameRecord], path: Path | str) -> int:
    """Write records as gzipped JSON-lines. Returns the count written."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with gzip.open(path, "wt", encoding="utf-8") as f:
        for r in records:
            f.write(r.to_json())
            f.write("\n")
            n += 1
    return n


def load_jsonl_gz(path: Path | str) -> list[GameRecord]:
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return [GameRecord.from_json(line) for line in f if line.strip()]


def iter_jsonl_gz(path: Path | str) -> Iterator[GameRecord]:
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield GameRecord.from_json(line)


# --------------------------------------------------------------------------
# Recorder: best-N / worst-N reservoirs + optional log-all
# --------------------------------------------------------------------------

KeyFn = Callable[[GameRecord], Any]


def default_key(r: GameRecord) -> tuple:
    """Rank key: higher ante first, then higher score. Deeper runs win."""
    return (r.final_ante, r.final_score)


class _Rev:
    """Reverse-order wrapper so a min-heap behaves as a max-heap."""

    __slots__ = ("k",)

    def __init__(self, k: Any):
        self.k = k

    def __lt__(self, other: "_Rev") -> bool:
        return other.k < self.k


class Recorder:
    """Ingests finished games; keeps the best-N and worst-N by ``key``.

    - best-N: a size-bounded min-heap; the smallest-key (worst of the best) is
      evicted when the reservoir overflows.
    - worst-N: a size-bounded max-heap (via ``_Rev``); the largest-key (best of
      the worst) is evicted.
    Both are O(log N) per game and never compare ``GameRecord`` objects
    (a monotonic counter breaks key ties). With ``log_all_path`` set, every
    record is also streamed to a jsonl.gz.

    Usage::

        with Recorder(best_n=10, worst_n=10,
                      log_all_path="analysis/out/all.jsonl.gz") as rec:
            for game in games:
                rec.add(game)
        best, worst = rec.best(), rec.worst()
    """

    def __init__(
        self,
        best_n: int = 10,
        worst_n: int = 10,
        key: KeyFn = default_key,
        log_all_path: Path | str | None = None,
    ):
        self.best_n = best_n
        self.worst_n = worst_n
        self.key = key
        self.n_seen = 0
        self._best: list[tuple[Any, int, GameRecord]] = []      # min-heap
        self._worst: list[tuple[_Rev, int, GameRecord]] = []    # max-heap
        self._counter = itertools.count()
        self._log_path = Path(log_all_path) if log_all_path else None
        self._log_fh = None
        if self._log_path is not None:
            self._log_path.parent.mkdir(parents=True, exist_ok=True)
            self._log_fh = gzip.open(self._log_path, "wt", encoding="utf-8")

    # -- ingest -------------------------------------------------------------

    def add(self, record: GameRecord) -> None:
        self.n_seen += 1
        k = self.key(record)
        c = next(self._counter)
        if self.best_n > 0:
            if len(self._best) < self.best_n:
                heapq.heappush(self._best, (k, c, record))
            elif k > self._best[0][0]:
                heapq.heapreplace(self._best, (k, c, record))
        if self.worst_n > 0:
            rk = _Rev(k)
            if len(self._worst) < self.worst_n:
                heapq.heappush(self._worst, (rk, c, record))
            elif rk > self._worst[0][0]:
                # heap top is the _Rev wrapping the LARGEST stored key; evict it
                # when the new key is smaller (rk > top in _Rev order).
                heapq.heapreplace(self._worst, (rk, c, record))
        if self._log_fh is not None:
            self._log_fh.write(record.to_json())
            self._log_fh.write("\n")

    def extend(self, records: Iterable[GameRecord]) -> None:
        for r in records:
            self.add(r)

    # -- results ------------------------------------------------------------

    def best(self) -> list[GameRecord]:
        """Best-N, best first (descending key)."""
        return [r for _, _, r in sorted(self._best, key=lambda t: t[0],
                                         reverse=True)]

    def worst(self) -> list[GameRecord]:
        """Worst-N, worst first (ascending key)."""
        return [r for rk, _, r in sorted(self._worst, key=lambda t: t[0].k)]

    # -- lifecycle ----------------------------------------------------------

    def close(self) -> None:
        if self._log_fh is not None:
            self._log_fh.close()
            self._log_fh = None

    def __enter__(self) -> "Recorder":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()
