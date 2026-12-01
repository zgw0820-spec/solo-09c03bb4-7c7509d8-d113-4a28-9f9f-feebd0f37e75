# GradientSync Sampler — reshard-aware sample scheduler

A FastAPI service plus a single-page operator console that hands out
per-rank sample ids for multi-GPU training **and keeps the same round's data
flowing after GPUs are added or removed mid-training**.

## What it guarantees

| Requirement | How it is met |
|---|---|
| One shuffled order per round | Seed → one permutation of `0..N-1`, persisted as a blob with a SHA-256 digest. |
| Each id appears exactly once per round | The permutation is sliced into consecutive global batches; padding only fills the tail. |
| Process count must divide the global batch | Validated on create, switch and confirm; the UI only offers divisors. |
| Tail padding never trains | Padding slots are serialised as `null` and flagged in the UI; per-rank `padding_slots` is reported. |
| Progress advances only by whole, in-order steps | `confirmed_steps` moves from `k` to `k+1` only when **every** rank of the current generation has acked step `k`, inside one SQLite transaction. |
| Switch resumes from the first unconfirmed batch | Switching re-shards the same slot sequence for the new rank count; progress and digest are untouched. |
| No regeneration of the whole round on switch | Only `process_count` and `generation` change; `order_blob` is never rewritten. |
| Late acks from old process groups are rejected | Every ack carries a `generation`; anything stale gets `409 stale_generation` and progress is unchanged. |
| Cheap confirmation receipts | `POST /confirm {"compact":true}` returns only `status` + `confirmed_steps`; an incomplete step additionally reports `acked_ranks`/`required_ranks`. The count is a single point read of a per-step ledger, never a read-back of the accepted rank list, so the work does not grow with the process group. |
| Re-reporting the same rank is idempotent | The same `(round, generation, step, rank)` ack collapses onto the primary key; it is counted once and can never advance the round early -- even when reports race. |
| Progress, receipts and count commit atomically | The ack row, the per-step count and `confirmed_steps` are written in one SQLite transaction; reset/switch move to a new generation, where recounting starts from zero. |
| Upgrade / restart keeps partial acks | `step_acks` rows are never rewritten. A volume created before the count ledger existed gets the ledger rebuilt from the stored receipts on first open, so a half-confirmed step stays half-confirmed. |

## Layout

```
app/
  engine.py     pure permutation / batching / sharding logic
  store.py      SQLite persistence + confirmation state machine
  main.py       FastAPI routes + models
  static/       operator console (index.html)
tests/
  test_engine.py   unit tests
  test_api.py      API contract tests (FastAPI TestClient)
  demo_flow.py     end-to-end script against a live server
Dockerfile, docker-compose.yml, requirements.txt
```

## Run with Docker Compose

```bash
docker compose up --build
# open http://localhost:8000
```

The SQLite database lives in the `sampler-data` volume (`/data/scheduler.db`),
so runs and progress survive container restarts.

## Run locally

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --port 8000
```

## Tests

```bash
python3 -m pytest -q
python3 tests/demo_flow.py http://127.0.0.1:8000   # needs a running server
```

## Using the console

1. Enter **样本总数**, **种子**, **全局批大小** and pick a **进程数** that divides it.
   Click **创建 / 载入轮次**.
2. The plan table lists, for the next few steps, every rank's slot range and
   sample ids; padding shows as a yellow `补位` chip.
3. **预取下一批** loads the next step's per-rank ids; **确认当前批** submits every
   remaining rank in order, showing one receipt per rank. Progress only moves
   when the whole step is confirmed.
4. **逐个确认本步各 rank** submits exactly one rank per click (rank 0, 1, 2 …),
   so each compact receipt can be read on its own. The **精简回执 / 完整回执**
   selector chooses between the lightweight and the original receipt shape;
   both can be mixed freely.
5. Change **进程数** at any time — the switch is immediate, progress is kept,
   and the next prefetch is re-cut for the new rank count from the same order.
6. **下一轮** is enabled once every step is confirmed; **重置进度** rewinds the
   demo.

## Simulating a process-group change from code

```python
# ack step 0 with the 2-process group
POST /api/runs/{id}/confirm {"generation":1,"process_count":2,"step":0,"rank":0}
POST /api/runs/{id}/confirm {"generation":1,"process_count":2,"step":0,"rank":1}

# replace the group with 4 processes
POST /api/runs/{id}/switch  {"process_count":4,"generation":1}

# the old group waking up late is rejected, progress stays at 1
POST /api/runs/{id}/confirm {"generation":1,"process_count":2,"step":1,"rank":0}
# -> 409 {"reason":"stale_generation"}

# the new group continues from step 1
GET  /api/runs/{id}/plan?start_step=1&num_steps=1
```

## Confirmation receipts: compact vs original

```python
# lightweight: success carries only status + step progress
POST /api/runs/{id}/confirm
{"generation":1,"process_count":4,"step":2,"rank":0,"compact":true}
# -> {"status":"advanced","confirmed_steps":3}

# still incomplete: adds the accepted count and the required total
POST /api/runs/{id}/confirm
{"generation":1,"process_count":4,"step":2,"rank":1,"compact":true}
# -> {"status":"partial","confirmed_steps":2,"acked_ranks":2,"required_ranks":4}

# the original shape is untouched when compact is omitted/false
POST /api/runs/{id}/confirm
{"generation":1,"process_count":4,"step":2,"rank":2}
# -> {"status":"partial","confirmed_steps":2,"missing_ranks":[3],"message":...,"run":{...}}
```

The two shapes can be mixed within one step. A compact receipt reads one point
row of the `step_ack_counts` ledger for the count and one point row of
`step_acks` for its own rank; neither grows with the number of ranks, and the
accepted rank list is never read back. The original shape additionally
assembles `missing_ranks`.

## API summary
| Method | Path | Purpose |
|---|---|---|
| GET | `/api/health` | liveness |
| GET | `/api/process-counts?global_batch=` | divisors of the batch size |
| POST | `/api/runs` | create a round (persists the order) |
| GET | `/api/runs` | list runs |
| GET | `/api/runs/{id}` | run summary, progress, digest, next-step preview |
| GET | `/api/runs/{id}/plan?start_step=&num_steps=` | per-rank assignment |
| GET | `/api/runs/{id}/order?offset=&limit=` | paginated whole-round order |
| POST | `/api/runs/{id}/switch` | change process count (new generation) |
| POST | `/api/runs/{id}/confirm` | one rank acknowledges one step (`compact: true` for the lightweight receipt) |
| POST | `/api/runs/{id}/next-round` | start the next round when complete |
| POST | `/api/runs/{id}/reset` | demo helper: rewind progress |
