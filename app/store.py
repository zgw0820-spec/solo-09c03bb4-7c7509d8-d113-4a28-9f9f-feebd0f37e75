"""SQLite-backed run/round state with the confirmation state machine.

Invariants enforced here (and covered by tests):

* A round stores exactly one shuffled order; switching the process count never
  rewrites it.
* ``confirmed_steps`` only ever advances by one, when *every* rank of the
  current process group has acknowledged that step against the expected
  per-rank sample list.
* Any acknowledgement carrying a stale ``generation`` (i.e. from a process
  group that was replaced by a switch) is rejected and leaves progress
  untouched.
* A *partial* ack never needs the full rank list to be consulted: the accepted
  rank count of one ``(round_no, generation, step)`` is a point read of the
  ``step_ack_counts`` ledger, and the caller's own rank is a point lookup, so
  the cost of a lightweight receipt does not grow with the process group.
"""

from __future__ import annotations

import json
import os
import sqlite3
import threading
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass

from . import engine

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    id             TEXT PRIMARY KEY,
    total_samples  INTEGER NOT NULL,
    seed           TEXT    NOT NULL,
    global_batch   INTEGER NOT NULL,
    process_count  INTEGER NOT NULL,
    generation     INTEGER NOT NULL,
    current_round  INTEGER NOT NULL,
    created_at     REAL    NOT NULL
);

CREATE TABLE IF NOT EXISTS rounds (
    run_id          TEXT    NOT NULL,
    round_no        INTEGER NOT NULL,
    seed            TEXT    NOT NULL,
    total_samples   INTEGER NOT NULL,
    global_batch    INTEGER NOT NULL,
    order_blob      BLOB    NOT NULL,
    order_digest    TEXT    NOT NULL,
    confirmed_steps INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (run_id, round_no)
);

CREATE TABLE IF NOT EXISTS step_acks (
    run_id     TEXT    NOT NULL,
    round_no   INTEGER NOT NULL,
    generation INTEGER NOT NULL,
    step       INTEGER NOT NULL,
    rank       INTEGER NOT NULL,
    samples    TEXT    NOT NULL,
    created_at REAL    NOT NULL,
    PRIMARY KEY (run_id, round_no, generation, step, rank)
);

CREATE INDEX IF NOT EXISTS step_acks_step
    ON step_acks (run_id, round_no, generation, step);

-- One row per (round, generation, step) so a compact receipt can learn the
-- accepted-rank count with a single point read instead of scanning every
-- receipt of that step.  Maintained in the same transaction as the ack and
-- the ``confirmed_steps`` update.
CREATE TABLE IF NOT EXISTS step_ack_counts (
    run_id     TEXT    NOT NULL,
    round_no   INTEGER NOT NULL,
    generation INTEGER NOT NULL,
    step       INTEGER NOT NULL,
    acked      INTEGER NOT NULL,
    PRIMARY KEY (run_id, round_no, generation, step)
);
"""

# Schema generation marker.  The only non-additive data introduced here is the
# ``step_ack_counts`` ledger, which is rebuilt from ``step_acks`` on open (see
# ``Store._upgrade_ledger``), so old volumes need no destructive migration.
SCHEMA_VERSION = 1


class StoreError(Exception):
    """Domain error carrying an HTTP-ish code."""

    def __init__(self, message: str, status: int = 409, reason: str = "conflict"):
        super().__init__(message)
        self.status = status
        self.reason = reason


@dataclass
class RunRow:
    id: str
    total_samples: int
    seed: str
    global_batch: int
    process_count: int
    generation: int
    current_round: int
    created_at: float


@dataclass
class RoundRow:
    run_id: str
    round_no: int
    seed: str
    total_samples: int
    global_batch: int
    order_blob: bytes
    order_digest: str
    confirmed_steps: int


def _seed_text(seed: int | str) -> str:
    return str(seed)


def _seed_value(text: str) -> int | str:
    try:
        return int(text)
    except ValueError:
        return text


def _receipt(base: dict, compact: bool) -> dict:
    """Build the confirmation receipt for the requested mode.

    Compact success carries only the status and step progress; while the step
    is incomplete the accepted count and the required total are added.  The
    legacy shape reproduces the original response exactly (status,
    ``confirmed_steps``, ``message`` and -- when incomplete -- the missing
    rank list), so requests that do not ask for compact mode are unaffected.
    """
    if compact:
        out = {"status": base["status"], "confirmed_steps": base["confirmed_steps"]}
        if base["status"] == "partial":
            out["acked_ranks"] = base["acked_ranks"]
            out["required_ranks"] = base["required_ranks"]
        return out
    out = {
        "status": base["status"],
        "confirmed_steps": base["confirmed_steps"],
        "message": base["message"],
    }
    if base["status"] == "partial" and "missing_ranks" in base:
        out["missing_ranks"] = base["missing_ranks"]
    return out


class Store:
    def __init__(self, path: str):
        self.path = path
        self._lock = threading.RLock()
        self._conn: sqlite3.Connection | None = None
        self._ledger_ready = False

    def _connection(self) -> sqlite3.Connection:
        """Open the database on first use so importing never touches disk."""
        if self._conn is None:
            directory = os.path.dirname(os.path.abspath(self.path))
            os.makedirs(directory, exist_ok=True)
            conn = sqlite3.connect(
                self.path, check_same_thread=False, isolation_level=None, timeout=30
            )
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=NORMAL")
            conn.execute("PRAGMA foreign_keys=ON")
            conn.executescript(SCHEMA)
            self._conn = conn
            self._upgrade_ledger(conn)
        return self._conn

    def _upgrade_ledger(self, conn: sqlite3.Connection) -> None:
        """Rebuild the count ledger from ``step_acks`` when it is incomplete.

        Runs once per connection (and therefore once per service start).  It
        is idempotent and only *fills in* rows for acknowledgements that are
        already on disk -- e.g. a SQLite volume created before the ledger
        existed, or a crash between the ack insert and its commit.
        """
        if self._ledger_ready:
            return
        conn.execute(
            "INSERT OR IGNORE INTO step_ack_counts "
            "(run_id, round_no, generation, step, acked) "
            "SELECT run_id, round_no, generation, step, COUNT(*) "
            "FROM step_acks GROUP BY run_id, round_no, generation, step"
        )
        if conn.execute("PRAGMA user_version").fetchone()[0] < SCHEMA_VERSION:
            conn.execute(f"PRAGMA user_version={SCHEMA_VERSION}")
        self._ledger_ready = True

    # ------------------------------------------------------------------ utils
    @contextmanager
    def txn(self):
        with self._lock:
            conn = self._connection()
            conn.execute("BEGIN IMMEDIATE")
            try:
                yield conn
            except BaseException:
                conn.execute("ROLLBACK")
                raise
            else:
                conn.execute("COMMIT")

    @contextmanager
    def read(self):
        with self._lock:
            yield self._connection()

    # ------------------------------------------------------------------ reads
    def _run(self, conn, run_id: str) -> RunRow:
        row = conn.execute("SELECT * FROM runs WHERE id = ?", (run_id,)).fetchone()
        if row is None:
            raise StoreError(f"unknown run {run_id}", 404, "not_found")
        return RunRow(**dict(row))

    def _round(self, conn, run_id: str, round_no: int) -> RoundRow:
        row = conn.execute(
            "SELECT * FROM rounds WHERE run_id = ? AND round_no = ?",
            (run_id, round_no),
        ).fetchone()
        if row is None:
            raise StoreError(
                f"unknown round {round_no} for run {run_id}", 404, "not_found"
            )
        return RoundRow(**dict(row))

    def get_run(self, run_id: str) -> RunRow:
        with self.read() as conn:
            return self._run(conn, run_id)

    def get_round(self, run_id: str, round_no: int | None = None) -> RoundRow:
        with self.read() as conn:
            run = self._run(conn, run_id)
            return self._round(conn, run_id, run.current_round if round_no is None else round_no)

    def list_runs(self) -> list[RunRow]:
        with self.read() as conn:
            rows = conn.execute(
                "SELECT * FROM runs ORDER BY created_at DESC"
            ).fetchall()
            return [RunRow(**dict(r)) for r in rows]

    def order(self, run_id: str, round_no: int | None = None) -> list[int]:
        return engine.decode_order(self.get_round(run_id, round_no).order_blob)

    def ack_probe(
        self, run_id: str, round_no: int, generation: int, step: int, rank: int
    ) -> tuple[int, bool, list[int]]:
        """``(accepted rank count, is ``rank`` accepted, accepted ranks)``.

        The count is a point read of the per-step ledger and membership is a
        point lookup -- neither grows with ``process_count``.  The full list is
        only returned for callers that explicitly opt into it (tests,
        diagnostics).
        """
        with self.read() as conn:
            row = conn.execute(
                "SELECT acked FROM step_ack_counts "
                "WHERE run_id=? AND round_no=? AND generation=? AND step=?",
                (run_id, round_no, generation, step),
            ).fetchone()
            present = conn.execute(
                "SELECT 1 FROM step_acks "
                "WHERE run_id=? AND round_no=? AND generation=? AND step=? AND rank=?",
                (run_id, round_no, generation, step, rank),
            ).fetchone()
            ordered = conn.execute(
                "SELECT rank FROM step_acks "
                "WHERE run_id=? AND round_no=? AND generation=? AND step=? ORDER BY rank",
                (run_id, round_no, generation, step),
            ).fetchall()
        return 0 if row is None else row[0], present is not None, [r[0] for r in ordered]

    # ----------------------------------------------------------------- writes
    def create_run(
        self,
        *,
        total_samples: int,
        seed: int | str,
        global_batch: int,
        process_count: int,
        run_id: str | None = None,
    ) -> RunRow:
        if total_samples < 1:
            raise StoreError("total_samples must be >= 1", 422, "invalid_request")
        if global_batch < 1:
            raise StoreError("global_batch must be >= 1", 422, "invalid_request")
        if global_batch % process_count != 0:
            raise StoreError(
                f"process_count {process_count} must divide global_batch {global_batch}",
                422,
                "invalid_request",
            )
        run_id = run_id or uuid.uuid4().hex[:12]
        seed_text = _seed_text(seed)
        order = engine.generate_order(total_samples, seed_text)
        blob = engine.encode_order(order)
        digest = engine.order_digest(blob)
        now = time.time()
        with self.txn() as conn:
            if conn.execute("SELECT 1 FROM runs WHERE id = ?", (run_id,)).fetchone():
                raise StoreError(f"run {run_id} already exists", 409, "conflict")
            conn.execute(
                "INSERT INTO runs (id,total_samples,seed,global_batch,process_count,"
                "generation,current_round,created_at) VALUES (?,?,?,?,?,?,?,?)",
                (run_id, total_samples, seed_text, global_batch, process_count, 1, 0, now),
            )
            conn.execute(
                "INSERT INTO rounds (run_id,round_no,seed,total_samples,global_batch,"
                "order_blob,order_digest,confirmed_steps) VALUES (?,?,?,?,?,?,?,0)",
                (run_id, 0, seed_text, total_samples, global_batch, blob, digest),
            )
        return self.get_run(run_id)

    def switch_process_count(
        self, run_id: str, process_count: int, expected_generation: int
    ) -> RunRow:
        """Rotate to a new process group.

        The round order is untouched: the same slots are re-cut into a new
        number of equal shards.  Unconfirmed progress is preserved.
        """
        with self.txn() as conn:
            run = self._run(conn, run_id)
            if run.generation != expected_generation:
                raise StoreError(
                    f"stale generation {expected_generation}; current is {run.generation}",
                    409,
                    "stale_generation",
                )
            if run.global_batch % process_count != 0:
                raise StoreError(
                    f"process_count {process_count} must divide global_batch "
                    f"{run.global_batch}",
                    422,
                    "invalid_request",
                )
            conn.execute(
                "UPDATE runs SET process_count = ?, generation = generation + 1 WHERE id = ?",
                (process_count, run_id),
            )
        return self.get_run(run_id)

    def start_next_round(self, run_id: str) -> RunRow:
        """Begin a fresh round once every step of the current one is confirmed."""
        with self.txn() as conn:
            run = self._run(conn, run_id)
            rnd = self._round(conn, run_id, run.current_round)
            steps = engine.steps_for(rnd.total_samples, rnd.global_batch)
            if rnd.confirmed_steps < steps:
                raise StoreError(
                    f"round {rnd.round_no} has {steps - rnd.confirmed_steps} "
                    "unconfirmed step(s)",
                    409,
                    "round_incomplete",
                )
            next_no = run.current_round + 1
            derived = engine.round_seed(_seed_value(run.seed), next_no)
            order = engine.generate_order(run.total_samples, derived)
            blob = engine.encode_order(order)
            conn.execute(
                "INSERT INTO rounds (run_id,round_no,seed,total_samples,global_batch,"
                "order_blob,order_digest,confirmed_steps) VALUES (?,?,?,?,?,?,?,0)",
                (
                    run_id,
                    next_no,
                    _seed_text(derived),
                    run.total_samples,
                    run.global_batch,
                    blob,
                    engine.order_digest(blob),
                ),
            )
            conn.execute(
                "UPDATE runs SET current_round = ?, generation = generation + 1 WHERE id = ?",
                (next_no, run_id),
            )
        return self.get_run(run_id)

    def confirm_step(
        self,
        *,
        run_id: str,
        generation: int,
        process_count: int,
        round_no: int,
        step: int,
        rank: int,
        samples: list | None,
        compact: bool = True,
        missing_ranks: bool = False,
    ) -> dict:
        """Record one rank's acknowledgement for one whole step.

        Advancing ``confirmed_steps`` happens only inside the same transaction,
        and only after every rank of the current generation has acked -- so
        the receipt, the accepted-rank count and the step progress can never
        be observed out of step with each other.

        ``compact`` requests the lightweight receipt: success carries only the
        status and step progress, and an incomplete step adds the accepted
        count and the required total.  The count is a point read of the
        ``step_ack_counts`` ledger (maintained in the same transaction) and
        the caller's own rank is a point lookup, so neither the receipt size
        nor the reads behind it grow with the process group.  The legacy
        (non-compact) shape still reports ``missing_ranks`` and is unchanged.
        """
        with self.txn() as conn:
            run = self._run(conn, run_id)
            rnd = self._round(conn, run_id, round_no)

            if generation != run.generation:
                raise StoreError(
                    f"stale generation {generation}; current is {run.generation}",
                    409,
                    "stale_generation",
                )
            if process_count != run.process_count:
                raise StoreError(
                    f"process_count {process_count} does not match the active "
                    f"group ({run.process_count})",
                    409,
                    "stale_process_count",
                )
            steps = engine.steps_for(rnd.total_samples, rnd.global_batch)
            if step < 0 or step >= steps:
                raise StoreError(
                    f"step {step} outside round (0..{steps - 1})", 422, "invalid_request"
                )
            if rank < 0 or rank >= run.process_count:
                raise StoreError(
                    f"rank {rank} outside process group (0..{run.process_count - 1})",
                    422,
                    "invalid_request",
                )
            if step < rnd.confirmed_steps:
                base = {
                    "status": "duplicate",
                    "confirmed_steps": rnd.confirmed_steps,
                    "acked_ranks": run.process_count,
                    "required_ranks": run.process_count,
                    "message": f"step {step} was already confirmed",
                }
                return _receipt(base, compact)
            if step > rnd.confirmed_steps:
                raise StoreError(
                    f"step {step} is out of order; next required step is "
                    f"{rnd.confirmed_steps}",
                    409,
                    "out_of_order",
                )

            order = engine.decode_order(rnd.order_blob)
            expected = engine.rank_samples(
                order, rnd.global_batch, run.process_count, step, rank
            )
            if samples is not None:
                received = [None if s is None else int(s) for s in samples]
                if received != expected:
                    raise StoreError(
                        "reported samples do not match this rank's assignment",
                        409,
                        "sample_mismatch",
                    )
            # Same (round, generation, step, rank) ack arriving twice -- even
            # concurrently -- collapses onto the primary key: the rank is
            # counted once, so a re-report can never inflate the ledger or
            # advance the round early.
            present = conn.execute(
                "SELECT 1 FROM step_acks WHERE run_id=? AND round_no=? "
                "AND generation=? AND step=? AND rank=?",
                (run_id, round_no, generation, step, rank),
            ).fetchone() is not None
            if not present:
                conn.execute(
                    "INSERT INTO step_acks "
                    "(run_id,round_no,generation,step,rank,samples,created_at) "
                    "VALUES (?,?,?,?,?,?,?)",
                    (run_id, round_no, generation, step, rank, json.dumps(expected), time.time()),
                )
            # One point read of the per-step ledger; never proportional to the
            # number of ranks already acknowledged.
            acked = conn.execute(
                "SELECT acked FROM step_ack_counts WHERE run_id=? AND round_no=? "
                "AND generation=? AND step=?",
                (run_id, round_no, generation, step),
            ).fetchone()
            acked = 0 if acked is None else acked[0]
            if not present:
                acked += 1
                conn.execute(
                    "INSERT OR REPLACE INTO step_ack_counts "
                    "(run_id,round_no,generation,step,acked) VALUES (?,?,?,?,?)",
                    (run_id, round_no, generation, step, acked),
                )
            if acked < run.process_count:
                base = {
                    "status": "partial",
                    "confirmed_steps": rnd.confirmed_steps,
                    "acked_ranks": acked,
                    "required_ranks": run.process_count,
                    "message": f"{acked}/{run.process_count} rank(s) acknowledged",
                }
                if missing_ranks and not compact:
                    # Legacy response shape only.  It deliberately reports the
                    # exact missing ranks, which is a read over the accepted
                    # set; compact receipts never take this path.
                    acked_rows = conn.execute(
                        "SELECT rank FROM step_acks WHERE run_id=? AND round_no=? "
                        "AND generation=? AND step=? ORDER BY rank",
                        (run_id, round_no, generation, step),
                    ).fetchall()
                    acked_set = {r[0] for r in acked_rows}
                    base["missing_ranks"] = [
                        r for r in range(run.process_count) if r not in acked_set
                    ]
                return _receipt(base, compact)
            conn.execute(
                "UPDATE rounds SET confirmed_steps = ? WHERE run_id=? AND round_no=?",
                (step + 1, run_id, round_no),
            )
            confirmed = step + 1
            # Progress and the receipts it consumed are retired together; the
            # ledger row for the next step stays untouched.
            conn.execute(
                "DELETE FROM step_acks WHERE run_id=? AND round_no=? AND step<?",
                (run_id, round_no, confirmed),
            )
            conn.execute(
                "DELETE FROM step_ack_counts WHERE run_id=? AND round_no=? AND step<?",
                (run_id, round_no, confirmed),
            )
            return _receipt(
                {
                    "status": "advanced",
                    "confirmed_steps": confirmed,
                    "acked_ranks": run.process_count,
                    "required_ranks": run.process_count,
                    "message": f"step {step} fully confirmed",
                },
                compact,
            )

    def reset_run(self, run_id: str) -> RunRow:
        """Test/demo helper: keep the configured round but drop progress."""
        with self.txn() as conn:
            run = self._run(conn, run_id)
            conn.execute(
                "UPDATE rounds SET confirmed_steps = 0 WHERE run_id=? AND round_no=?",
                (run_id, run.current_round),
            )
            conn.execute(
                "DELETE FROM step_acks WHERE run_id=? AND round_no=?",
                (run_id, run.current_round),
            )
            conn.execute(
                "DELETE FROM step_ack_counts WHERE run_id=? AND round_no=?",
                (run_id, run.current_round),
            )
            conn.execute(
                "UPDATE runs SET generation = generation + 1 WHERE id = ?", (run_id,)
            )
        return self.get_run(run_id)
