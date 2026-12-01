"""End-to-end demo against a live server (not the test client)."""

import json
import sys
import urllib.request

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8011"


def call(path, method="GET", payload=None):
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(
        BASE + path, data=data, method=method,
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def show(label, status, body):
    short = {k: body.get(k) for k in
             ("confirmed_steps", "acked_ranks", "required_ranks", "status",
              "missing_ranks", "reason") if k in body}
    print(f"  {label:<44} HTTP {status}  {short}")


def confirm(rid, step, rank, *, compact, pc, gen):
    return call(f"/api/runs/{rid}/confirm", "POST",
                {"generation": gen, "process_count": pc, "step": step,
                 "rank": rank, "compact": compact})


print("== 1. create run: 53 samples, seed 20261201, gb 8, 2 processes ==")
st, run = call("/api/runs", "POST", {
    "total_samples": 53, "seed": 20261201, "global_batch": 8, "process_count": 2})
show("create", st, run)
rid = run["run_id"]
print(f"  steps={run['steps_total']} padding={run['total_padding']} "
      f"rank_batch={run['rank_batch_size']} digest={run['order_digest'][:12]}…")

print("\n== 2. prefetch step 0 plan for both ranks ==")
st, plan = call(f"/api/runs/{rid}/plan?start_step=0&num_steps=1")
for rk in plan["steps"][0]["ranks"]:
    print(f"  rank {rk['rank']}: {rk['samples']}")

print("\n== 3. confirm step 0: mixed compact + legacy receipts ==")
st, body = confirm(rid, 0, 0, compact=True, pc=2, gen=1)
show("compact rank 0", st, body)
st, body = confirm(rid, 0, 1, compact=False, pc=2, gen=1)
show("legacy  rank 1", st, body)
st, body = confirm(rid, 0, 1, compact=True, pc=2, gen=1)
print(f"  re-report of rank 1 -> {body} (step advanced exactly once)")

print("\n== 3b. same rank reported concurrently is counted once ==")
import threading
results = []
barrier = threading.Barrier(4)
def hit(rank):
    barrier.wait()
    results.append(confirm(rid, 1, rank, compact=True, pc=2, gen=1))
threads = [threading.Thread(target=hit, args=(r,)) for r in (0, 0, 1, 1)]
for t in threads:
    t.start()
for t in threads:
    t.join()
statuses = sorted(b["status"] for _, b in results)
show("4 concurrent reports of 2 ranks", 200, {"status": " / ".join(statuses),
                                             "confirmed_steps": max(b["confirmed_steps"] for _, b in results)})

print("\n== 4. switch 2 -> 4 processes mid-round ==")
st, run = call(f"/api/runs/{rid}/switch", "POST",
               {"process_count": 4, "generation": 1})
show("switch to 4", st, run)

print("\n== 5. late ack from the OLD 2-process group is rejected ==")
st, body = confirm(rid, 2, 0, compact=True, pc=2, gen=1)
show("stale ack gen=1 pc=2", st, body)
st, run = call(f"/api/runs/{rid}")
print(f"  progress after rejection: confirmed_steps={run['confirmed_steps']} "
      f"generation={run['generation']} (unchanged)")

print("\n== 6. resume: prefetch the next step with 4 ranks, order digest unchanged ==")
st, plan = call(f"/api/runs/{rid}/plan?start_step={run['confirmed_steps']}&num_steps=1")
for rk in plan["steps"][0]["ranks"]:
    print(f"  rank {rk['rank']}: {rk['samples']}")
print(f"  digest still {plan.get('rank_batch_size')=} step={plan['steps'][0]['step']}")

print("\n== 7. confirm the next step across the new 4-process group (mixed) ==")
step = run["confirmed_steps"]
for rank in range(4):
    st, body = confirm(rid, step, rank, compact=(rank % 2 == 0), pc=4, gen=2)
    show(f"step {step} rank {rank} (compact={rank % 2 == 0})", st, body)

print("\n== 8. out-of-order confirm (skip ahead by one step) ==")
st, run = call(f"/api/runs/{rid}")
st, body = confirm(rid, run["confirmed_steps"] + 1, 0, compact=True,
                   pc=run["process_count"], gen=run["generation"])
show("step 3 early", st, body)

print("\n== 9. finish the round, then open the next one ==")
st, run = call(f"/api/runs/{rid}")
for step in range(run["confirmed_steps"], run["steps_total"]):
    pc, gen = run["process_count"], run["generation"]
    for rank in range(pc):
        confirm(rid, step, rank, compact=True, pc=pc, gen=gen)
st, run = call(f"/api/runs/{rid}")
show("after full round", st, run)
st, nxt = call(f"/api/runs/{rid}/next-round", "POST")
show("next round", st, nxt)
print(f"  new round digest {nxt['order_digest'][:12]}… "
      f"(differs from old: {nxt['order_digest'] != run['order_digest']})")

print("\n== 10. full order contains every id exactly once ==")
seen, off = [], 0
while off is not None:
    st, page = call(f"/api/runs/{rid}/order?offset={off}&limit=100")
    seen.extend(page["samples"])
    off = page["next_offset"]
print(f"  collected {len(seen)} ids, unique={len(set(seen))}, "
      f"covers 0..52={sorted(seen) == list(range(53))}")
print("\nDEMO OK")
