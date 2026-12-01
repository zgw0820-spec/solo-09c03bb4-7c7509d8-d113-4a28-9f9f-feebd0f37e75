"""API-level tests covering the reshard/resume contract."""

import pytest
from fastapi.testclient import TestClient

from app.main import create_app


@pytest.fixture()
def client(tmp_path):
    app = create_app(str(tmp_path / "test.db"))
    with TestClient(app) as c:
        yield c


def make_run(client, total=53, seed=20261201, gb=8, pc=2):
    res = client.post(
        "/api/runs",
        json={
            "total_samples": total,
            "seed": seed,
            "global_batch": gb,
            "process_count": pc,
        },
    )
    assert res.status_code == 201, res.text
    return res.json()


def confirm_all(client, run, step, pc=None, gen=None):
    pc = run["process_count"] if pc is None else pc
    gen = run["generation"] if gen is None else gen
    out = []
    for rank in range(pc):
        res = client.post(
            f"/api/runs/{run['run_id']}/confirm",
            json={
                "generation": gen,
                "process_count": pc,
                "step": step,
                "rank": rank,
            },
        )
        out.append(res)
    return out


def test_create_run_and_plan_shape(client):
    run = make_run(client)
    assert run["steps_total"] == 7
    assert run["confirmed_steps"] == 0
    assert run["rank_batch_size"] == 4
    assert run["total_padding"] == 3

    plan = client.get(f"/api/runs/{run['run_id']}/plan?num_steps=7").json()
    assert len(plan["steps"]) == 7
    last = plan["steps"][-1]
    assert last["padding_slots"] == 3
    # padding appears only in the final rank(s)
    flat = [v for r in last["ranks"] for v in r["samples"]]
    assert flat.count(None) == 3
    assert flat[-3:] == [None, None, None]


def test_process_count_must_divide_global_batch(client):
    res = client.post(
        "/api/runs",
        json={"total_samples": 10, "seed": 1, "global_batch": 8, "process_count": 3},
    )
    assert res.status_code == 422


def test_progress_advances_only_after_every_rank(client):
    run = make_run(client)
    rid = run["run_id"]
    body = {"generation": 1, "process_count": 2, "step": 0, "rank": 0}
    res = client.post(f"/api/runs/{rid}/confirm", json=body).json()
    assert res["status"] == "partial"
    assert res["missing_ranks"] == [1]
    assert res["confirmed_steps"] == 0

    res = client.post(
        f"/api/runs/{rid}/confirm",
        json={"generation": 1, "process_count": 2, "step": 0, "rank": 1},
    ).json()
    assert res["status"] == "advanced"
    assert res["confirmed_steps"] == 1
    assert client.get(f"/api/runs/{rid}").json()["confirmed_steps"] == 1


def test_out_of_order_confirmation_rejected(client):
    run = make_run(client)
    rid = run["run_id"]
    res = client.post(
        f"/api/runs/{rid}/confirm",
        json={"generation": 1, "process_count": 2, "step": 2, "rank": 0},
    )
    assert res.status_code == 409
    assert res.json()["reason"] == "out_of_order"
    assert client.get(f"/api/runs/{rid}").json()["confirmed_steps"] == 0


def test_sample_mismatch_rejected(client):
    run = make_run(client)
    rid = run["run_id"]
    res = client.post(
        f"/api/runs/{rid}/confirm",
        json={
            "generation": 1,
            "process_count": 2,
            "step": 0,
            "rank": 0,
            "samples": [999, 998, 997, 996],
        },
    )
    assert res.status_code == 409
    assert res.json()["reason"] == "sample_mismatch"


def test_switch_preserves_progress_and_order(client):
    run = make_run(client)
    rid = run["run_id"]
    confirm_all(client, run, 0)
    order_before = client.get(f"/api/runs/{rid}/order?limit=100").json()

    res = client.post(
        f"/api/runs/{rid}/switch", json={"process_count": 4, "generation": 1}
    )
    assert res.status_code == 200, res.text
    switched = res.json()
    assert switched["process_count"] == 4
    assert switched["generation"] == 2
    assert switched["confirmed_steps"] == 1
    assert switched["next_step"] == 1
    assert switched["rank_batch_size"] == 2
    assert switched["order_digest"] == order_before["order_digest"]

    # The very next batch resumes at step 1 and is re-cut for 4 ranks.
    plan = client.get(f"/api/runs/{rid}/plan?start_step=1&num_steps=1").json()
    assert plan["steps"][0]["step"] == 1
    assert [len(r["samples"]) for r in plan["steps"][0]["ranks"]] == [2, 2, 2, 2]


def test_stale_generation_ack_rejected_progress_unchanged(client):
    run = make_run(client)
    rid = run["run_id"]
    confirm_all(client, run, 0)  # gen 1 progress = 1
    client.post(f"/api/runs/{rid}/switch", json={"process_count": 4, "generation": 1})

    # Late ack from the replaced 2-process group, targeting the now-current step.
    res = client.post(
        f"/api/runs/{rid}/confirm",
        json={"generation": 1, "process_count": 2, "step": 1, "rank": 0},
    )
    assert res.status_code == 409
    assert res.json()["reason"] == "stale_generation"
    after = client.get(f"/api/runs/{rid}").json()
    assert after["confirmed_steps"] == 1
    assert after["generation"] == 2


def test_stale_ack_for_already_confirmed_step_also_rejected(client):
    run = make_run(client)
    rid = run["run_id"]
    confirm_all(client, run, 0)
    client.post(f"/api/runs/{rid}/switch", json={"process_count": 4, "generation": 1})
    res = client.post(
        f"/api/runs/{rid}/confirm",
        json={"generation": 1, "process_count": 4, "step": 0, "rank": 0},
    )
    assert res.status_code == 409
    assert res.json()["reason"] == "stale_generation"


def test_switch_rejects_bad_process_count(client):
    run = make_run(client)
    res = client.post(
        f"/api/runs/{run['run_id']}/switch",
        json={"process_count": 3, "generation": 1},
    )
    assert res.status_code == 422


def test_switch_with_stale_expected_generation_rejected(client):
    run = make_run(client)
    rid = run["run_id"]
    client.post(f"/api/runs/{rid}/switch", json={"process_count": 4, "generation": 1})
    res = client.post(
        f"/api/runs/{rid}/switch", json={"process_count": 2, "generation": 1}
    )
    assert res.status_code == 409
    assert res.json()["reason"] == "stale_generation"


def test_full_round_then_next_round(client):
    run = make_run(client, total=10, gb=4, pc=2)
    rid = run["run_id"]
    for step in range(run["steps_total"]):
        confirm_all(client, run, step)
    done = client.get(f"/api/runs/{rid}").json()
    assert done["confirmed_steps"] == done["steps_total"]
    assert done["round_complete"] is True
    assert done["next_step"] is None

    nxt = client.post(f"/api/runs/{rid}/next-round").json()
    assert nxt["current_round"] == 1
    assert nxt["confirmed_steps"] == 0
    assert nxt["generation"] == 2
    assert nxt["order_digest"] != done["order_digest"]


def test_next_round_blocked_until_complete(client):
    run = make_run(client)
    res = client.post(f"/api/runs/{run['run_id']}/next-round")
    assert res.status_code == 409
    assert res.json()["reason"] == "round_incomplete"


def test_switching_mid_round_reproduces_identical_global_slots(client):
    """Switch 2 -> 4 -> 2 after step 0 and verify step 1 slots are unchanged."""
    run = make_run(client, total=64, gb=16, pc=2)
    rid = run["run_id"]
    before = client.get(f"/api/runs/{rid}/plan?start_step=1&num_steps=1").json()
    before_flat = [v for r in before["steps"][0]["ranks"] for v in r["samples"]]

    client.post(f"/api/runs/{rid}/switch", json={"process_count": 4, "generation": 1})
    mid = client.get(f"/api/runs/{rid}/plan?start_step=1&num_steps=1").json()
    mid_flat = [v for r in mid["steps"][0]["ranks"] for v in r["samples"]]
    client.post(f"/api/runs/{rid}/switch", json={"process_count": 2, "generation": 2})
    after = client.get(f"/api/runs/{rid}/plan?start_step=1&num_steps=1").json()
    after_flat = [v for r in after["steps"][0]["ranks"] for v in r["samples"]]

    assert before_flat == mid_flat == after_flat


def test_order_contains_every_id_exactly_once_via_api(client):
    run = make_run(client, total=333, gb=16, pc=4)
    seen = []
    offset = 0
    while offset is not None:
        page = client.get(
            f"/api/runs/{run['run_id']}/order?offset={offset}&limit=100"
        ).json()
        seen.extend(page["samples"])
        offset = page["next_offset"]
    assert sorted(seen) == list(range(333))


def test_health(client):
    assert client.get("/api/health").json() == {"status": "ok"}


# --------------------------------------------------------------- compact mode


def confirm(client, run, step, rank, compact=None, gen=None, pc=None):
    body = {
        "generation": run["generation"] if gen is None else gen,
        "process_count": run["process_count"] if pc is None else pc,
        "step": step,
        "rank": rank,
    }
    if compact is not None:
        body["compact"] = compact
    return client.post(f"/api/runs/{run['run_id']}/confirm", json=body)


def test_compact_success_only_status_and_progress(client):
    run = make_run(client)
    first = confirm(client, run, 0, 0, compact=True)
    assert first.status_code == 200, first.text
    assert first.json() == {
        "status": "partial",
        "confirmed_steps": 0,
        "acked_ranks": 1,
        "required_ranks": 2,
    }

    last = confirm(client, run, 0, 1, compact=True)
    assert last.json() == {"status": "advanced", "confirmed_steps": 1}
    assert "run" not in last.json()
    assert "missing_ranks" not in last.json()


def test_compact_duplicate_is_idempotent(client):
    run = make_run(client)
    confirm(client, run, 0, 0, compact=True)
    confirm(client, run, 0, 0, compact=True)  # re-report of the same rank
    body = confirm(client, run, 0, 1, compact=True).json()
    assert body == {"status": "advanced", "confirmed_steps": 1}
    assert client.get(f"/api/runs/{run['run_id']}").json()["confirmed_steps"] == 1


def test_legacy_request_shape_unchanged(client):
    run = make_run(client)
    body = confirm(client, run, 0, 0).json()
    assert body["status"] == "partial"
    assert body["missing_ranks"] == [1]
    assert body["confirmed_steps"] == 0
    assert body["run"]["run_id"] == run["run_id"]

    body = confirm(client, run, 0, 1).json()
    assert body["status"] == "advanced"
    assert body["confirmed_steps"] == 1
    assert "run" in body


def test_mixed_compact_and_legacy(client):
    run = make_run(client)
    assert confirm(client, run, 0, 0, compact=True).json() == {
        "status": "partial", "confirmed_steps": 0,
        "acked_ranks": 1, "required_ranks": 2,
    }
    body = confirm(client, run, 0, 1, compact=False).json()
    assert body["status"] == "advanced"
    assert body["confirmed_steps"] == 1
    # next step mixes the other way round
    assert confirm(client, run, 1, 0, compact=False).json()["status"] == "partial"
    assert confirm(client, run, 1, 1, compact=True).json() == {
        "status": "advanced", "confirmed_steps": 2,
    }


def test_compact_work_does_not_scale_with_process_group(tmp_path):
    """Compact receipts stay O(1): the count probe is a point read."""
    import sqlite3

    app = create_app(str(tmp_path / "scan.db"))
    store = app.state.store
    run = store.create_run(
        total_samples=8192, seed=7, global_batch=1024, process_count=1024
    )
    statements: list[str] = []
    orig = store.confirm_step

    def traced(**kwargs):
        conn = store._connection()
        conn.set_trace_callback(statements.append)
        try:
            return orig(**kwargs)
        finally:
            conn.set_trace_callback(None)

    store.confirm_step = traced  # type: ignore[method-assign]
    ranks = list(range(0, 1024, 137))
    for rank in ranks:
        out = store.confirm_step(
            run_id=run.id, generation=1, process_count=1024, round_no=0,
            step=0, rank=rank, samples=None, compact=True,
        )
        assert out["status"] == "partial"
        assert "missing_ranks" not in out
    # No statement may scan the whole per-step receipt set.
    assert not any("ORDER BY rank" in s for s in statements), statements
    assert not any("COUNT(*) FROM step_acks" in s for s in statements), statements

    count, present, _ = store.ack_probe(run.id, 0, 1, 0, 0)
    assert count == len(ranks) and present
    # A re-report of an accepted rank does not double the ledger.
    store.confirm_step(
        run_id=run.id, generation=1, process_count=1024, round_no=0,
        step=0, rank=ranks[1], samples=None, compact=True,
    )
    count2, _, _ = store.ack_probe(run.id, 0, 1, 0, ranks[1])
    assert count2 == count
    # ... and the live ledger row matches the distinct accepted ranks.
    conn = sqlite3.connect(str(tmp_path / "scan.db"))
    ledger = conn.execute("SELECT acked FROM step_ack_counts WHERE step=0").fetchone()[0]
    distinct = conn.execute("SELECT COUNT(DISTINCT rank) FROM step_acks WHERE step=0").fetchone()[0]
    conn.close()
    assert ledger == distinct == count2


def test_concurrent_same_rank_reports_count_once(client):
    """Two simultaneous reports of the same rank must not advance a 1-rank step."""
    run = make_run(client, gb=1, pc=1)  # 1 rank -> a single ack advances
    rid = run["run_id"]
    body = {
        "generation": 1, "process_count": 1, "step": 0, "rank": 0, "compact": True,
    }
    import threading

    responses: list = []
    barrier = threading.Barrier(8)

    def hit():
        barrier.wait()
        responses.append(client.post(f"/api/runs/{rid}/confirm", json=body))

    threads = [threading.Thread(target=hit) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert all(r.status_code == 200 for r in responses)
    statuses = sorted(r.json()["status"] for r in responses)
    assert statuses == ["advanced"] + ["duplicate"] * 7
    assert client.get(f"/api/runs/{rid}").json()["confirmed_steps"] == 1


def test_new_generation_recounts_from_zero(client):
    run = make_run(client)
    rid = run["run_id"]
    confirm(client, run, 0, 0, compact=True)  # gen 1 group: 1/2 on step 0
    client.post(f"/api/runs/{rid}/switch", json={"process_count": 4, "generation": 1})

    # The same step, same rank, but the new group's generation starts clean.
    out = confirm(client, run, 0, 0, compact=True, gen=2, pc=4).json()
    assert out == {
        "status": "partial", "confirmed_steps": 0,
        "acked_ranks": 1, "required_ranks": 4,
    }
    # ... and a late report from the retired group cannot pull it forward.
    stale = confirm(client, run, 0, 1, compact=True, gen=1, pc=2)
    assert stale.status_code == 409
    assert stale.json()["reason"] == "stale_generation"
    # The new group has to supply all four ranks of its own generation.
    for rank in range(1, 4):
        assert confirm(client, run, 0, rank, compact=True, gen=2, pc=4).json()["status"] == (
            "advanced" if rank == 3 else "partial"
        )
    assert client.get(f"/api/runs/{rid}").json()["confirmed_steps"] == 1


def test_reset_recounts_from_new_generation(client):
    run = make_run(client)
    rid = run["run_id"]
    confirm(client, run, 0, 0, compact=True)
    client.post(f"/api/runs/{rid}/reset")
    out = confirm(client, run, 0, 0, compact=True, gen=2).json()
    assert out["acked_ranks"] == 1
    assert out["required_ranks"] == 2
    assert out["confirmed_steps"] == 0


def test_partial_acks_survive_restart(tmp_path):
    """A partial current-step ack is still valid after the store reopens."""
    db = str(tmp_path / "restart.db")
    app1 = create_app(db)
    with TestClient(app1) as c1:
        run = make_run(c1)
        rid = run["run_id"]
        out = confirm(c1, run, 0, 0, compact=True).json()
        assert out["acked_ranks"] == 1

    app2 = create_app(db)  # simulates a service restart on the same volume
    with TestClient(app2) as c2:
        after = confirm(c2, run, 0, 0, compact=True).json()
        assert after == {
            "status": "partial", "confirmed_steps": 0,
            "acked_ranks": 1, "required_ranks": 2,
        }
        done = confirm(c2, run, 0, 1, compact=True).json()
        assert done == {"status": "advanced", "confirmed_steps": 1}


def test_old_volume_without_ledger_upgrades(tmp_path):
    """A pre-ledger SQLite volume keeps its partial acks on upgrade."""
    import sqlite3
    import time

    from app import engine, store as store_mod

    db = str(tmp_path / "legacy.db")
    # Build the old layout: same tables, minus the step_ack_counts ledger.
    old_schema = store_mod.SCHEMA.split("CREATE TABLE IF NOT EXISTS step_ack_counts")[0]
    conn = sqlite3.connect(db)
    conn.executescript(old_schema)
    conn.execute("DROP TABLE IF EXISTS step_ack_counts")
    blob = engine.encode_order(engine.generate_order(4, "s"))
    conn.execute("INSERT INTO runs VALUES ('legacy01',4,'s',2,2,1,0,?)", (time.time(),))
    conn.execute(
        "INSERT INTO rounds VALUES ('legacy01',0,'s',4,2,?,?,0)", (blob, "digest")
    )
    conn.execute(
        "INSERT INTO step_acks VALUES ('legacy01',0,1,0,0,'[]',?)", (time.time(),)
    )
    conn.commit()
    conn.close()

    app = create_app(db)
    with TestClient(app) as c:
        out = confirm(c, {"run_id": "legacy01"}, 0, 1, compact=True, gen=1, pc=2).json()
        assert out == {"status": "advanced", "confirmed_steps": 1}
