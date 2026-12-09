"""Job status over server-sent events, backed by the job store (memory, or Redis via fakeredis).

* /api/events streams every status change and ends when the plan is done
* the stream needs the plan's key (404 without it, like every other plan endpoint)
* with Redis, another instance (no local files) can stream and poll the plan
* a queued / running plan whose engine stopped (no heartbeat) is reported as failed, not waited on forever
"""
import asyncio
import json
import os
import sys
import threading
import time

import pytest

os.environ.update(P3D_NO_MAIN="1", P3D_NO_INSTALL="1", MPLBACKEND="Agg")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "app"))

import jobstore  # noqa: E402


def events(body):
    out = []
    for block in body.split("\n\n"):
        data = [l[5:].strip() for l in block.split("\n") if l.startswith("data:")]
        if data:
            out.append(json.loads("\n".join(data)))
    return out


def fake_job(S, job, steps, delay=0.3):
    """Register a plan the way /api/convert does, then move it through `steps` on a thread."""
    os.makedirs(os.path.join(S.JOBS, job), exist_ok=True)
    key = S.new_key(job)
    S._set(job, state="queued", progress=0.0, queued_at=time.time(), msg="Starting")
    S.RUNNING_HERE.add(job)

    def go():
        for kw in steps:
            time.sleep(delay)
            S._set(job, **kw)
        S.RUNNING_HERE.discard(job)
    threading.Thread(target=go, daemon=True).start()
    return key


@pytest.fixture
def server_with(monkeypatch):
    import server as S
    from fastapi.testclient import TestClient
    saved = S.STORE

    def use(store):
        S.STORE = store
        return S, TestClient(S.app)
    yield use
    S.STORE = saved


STEPS = [dict(state="running", progress=0.15, msg="Detecting walls"),
         dict(progress=0.45, msg="Solving geometry"),
         dict(state="done", progress=1.0, msg="Done in 1 s")]


@pytest.mark.parametrize("backend", ["memory", "redis"])
def test_events_stream_until_done(server_with, backend):
    if backend == "redis":
        fakeredis = pytest.importorskip("fakeredis")
        srv = fakeredis.FakeServer()
        store = jobstore.RedisStore("redis://fake", client=fakeredis.FakeRedis(server=srv, decode_responses=True),
                                    aclient=fakeredis.FakeAsyncRedis(server=srv, decode_responses=True))
    else:
        store = jobstore.MemoryStore()
    S, c = server_with(store)
    job = "evt" + backend
    key = fake_job(S, job, STEPS)
    with c.stream("GET", "/api/events/" + job, headers={"X-Plan-Key": key}) as r:
        assert r.status_code == 200 and r.headers["content-type"].startswith("text/event-stream")
        body = "".join(r.iter_text())
    seen = events(body)
    assert seen[-1]["state"] == "done"
    assert [s["msg"] for s in seen][-3:] == ["Detecting walls", "Solving geometry", "Done in 1 s"]
    assert c.get("/api/events/" + job).status_code == 404                       # no key
    assert c.get("/api/events/" + job, headers={"X-Plan-Key": "wrong"}).status_code == 404


def test_redis_shares_jobs_between_instances(server_with, tmp_path, monkeypatch):
    fakeredis = pytest.importorskip("fakeredis")
    srv = fakeredis.FakeServer()
    store = jobstore.RedisStore("redis://fake", client=fakeredis.FakeRedis(server=srv, decode_responses=True),
                                aclient=fakeredis.FakeAsyncRedis(server=srv, decode_responses=True))
    S, c = server_with(store)
    job = "shared01"
    key = fake_job(S, job, STEPS, delay=0.05)
    time.sleep(0.5)
    # "another instance": none of this plan's files or memory, only Redis
    import shutil
    shutil.rmtree(os.path.join(S.JOBS, job))
    S.STATUS.pop(job, None)
    r = c.get("/api/status/" + job, headers={"X-Plan-Key": key})
    assert r.status_code == 200 and r.json()["state"] == "done"
    with c.stream("GET", "/api/events/" + job, headers={"X-Plan-Key": key}) as r:
        assert events("".join(r.iter_text()))[-1]["state"] == "done"


def test_dead_engine_is_reported(server_with, monkeypatch):
    S, c = server_with(jobstore.MemoryStore())
    job = "stale01"
    os.makedirs(os.path.join(S.JOBS, job), exist_ok=True)
    key = S.new_key(job)
    S._set(job, state="running", progress=0.3, queued_at=time.time(), msg="Detecting walls")
    S.STORE._st[job]["beat"] = time.time() - jobstore.STALE_S - 5      # its engine stopped beating
    S.STATUS.pop(job, None)
    with c.stream("GET", "/api/events/" + job, headers={"X-Plan-Key": key}) as r:
        last = events("".join(r.iter_text()))[-1]
    assert last["state"] == "error" and "restarted" in last["msg"]


def test_memory_store_publish_reaches_subscriber():
    st = jobstore.MemoryStore()

    async def go():
        sub = st.subscribe("j", 1)
        assert await sub.__anext__() == ""
        threading.Timer(0.1, st.save, args=("j", {"state": "running"})).start()
        msg = await sub.__anext__()
        await sub.aclose()
        return json.loads(msg)
    assert asyncio.run(go())["state"] == "running"
    assert jobstore.is_stale({"state": "running", "beat": 0}) and not jobstore.is_stale({"state": "done", "beat": 0})
