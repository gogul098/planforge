"""Job status store for the engine: where a plan's progress lives and how watchers hear about it.

REDIS_URL set   -> Redis. Status is a JSON value (pf:job:<id>), every change is published on the channel
                   pf:job:<id>, the plan's key hash is kept next to it (pf:key:<id>) and the queue is a sorted set
                   (pf:queue). Survives an engine restart and is shared by every instance.
REDIS_URL unset -> in this process only (the old behaviour), with the same publish / subscribe interface.

A running job refreshes a heartbeat ("beat") every few seconds. A queued / running status whose heartbeat stopped
belongs to an engine that restarted mid-plan: is_stale() says so and the server reports it instead of waiting forever.
"""
import asyncio
import json
import os
import threading
import time

TTL_S = int(float(os.environ.get("PLANFORGE_JOB_TTL_H", "24")) * 3600)
STALE_S = float(os.environ.get("PLANFORGE_STALE_S", "90"))      # no heartbeat for this long -> the job is dead
PREFIX = os.environ.get("PLANFORGE_REDIS_PREFIX", "pf:")


def is_stale(st, now=None):
    if not st or st.get("state") not in ("queued", "running"):
        return False
    beat = st.get("beat") or st.get("queued_at") or 0
    return (now or time.time()) - beat > STALE_S


class MemoryStore:
    kind = "memory"

    def __init__(self):
        self._st, self._keys, self._subs = {}, {}, {}
        self._lock = threading.Lock()

    def get(self, job):
        with self._lock:
            st = self._st.get(job)
            return dict(st) if st else None

    def save(self, job, st):
        with self._lock:
            self._st[job] = dict(st)
            subs = list(self._subs.get(job, ()))
        msg = json.dumps(st, default=str)
        for loop, q in subs:                         # watchers may sit on another thread's event loop
            try:
                loop.call_soon_threadsafe(q.put_nowait, msg)
            except RuntimeError:                     # that loop has closed: the watcher left
                pass

    def drop(self, job):
        with self._lock:
            self._st.pop(job, None)
            self._keys.pop(job, None)

    def set_key(self, job, h):
        with self._lock:
            self._keys[job] = h

    def get_key(self, job):
        with self._lock:
            return self._keys.get(job)

    def queue(self):
        with self._lock:
            q = [(v.get("queued_at", 0), j) for j, v in self._st.items() if v.get("state") in ("queued", "running")]
        return [j for _, j in sorted(q)]

    async def subscribe(self, job, timeout):
        """Async iterator of status JSON strings for this job. Yields "" once subscribed (read the current status
        after that, so no change is missed) and None after `timeout` s of silence."""
        loop, q = asyncio.get_running_loop(), asyncio.Queue()
        with self._lock:
            self._subs.setdefault(job, []).append((loop, q))
        yield ""
        try:
            while True:
                try:
                    yield await asyncio.wait_for(q.get(), timeout)
                except asyncio.TimeoutError:
                    yield None
        finally:
            with self._lock:
                subs = self._subs.get(job, [])
                if (loop, q) in subs:
                    subs.remove((loop, q))
                if not subs:
                    self._subs.pop(job, None)


class RedisStore:
    kind = "redis"

    def __init__(self, url, client=None, aclient=None):
        import redis
        import redis.asyncio as aredis
        self.r = client or redis.Redis.from_url(url, decode_responses=True, socket_timeout=10,
                                                health_check_interval=30)
        self._aclient = aclient
        self._url = url
        self._aredis = aredis

    def _k(self, kind, job):
        return "{}{}:{}".format(PREFIX, kind, job)

    def get(self, job):
        raw = self.r.get(self._k("job", job))
        return json.loads(raw) if raw else None

    def save(self, job, st):
        msg = json.dumps(st, default=str)
        p = self.r.pipeline()
        p.set(self._k("job", job), msg, ex=TTL_S)
        if st.get("state") in ("queued", "running"):
            p.zadd(PREFIX + "queue", {job: st.get("queued_at", time.time())})
        else:
            p.zrem(PREFIX + "queue", job)
        p.publish(self._k("job", job), msg)
        p.execute()

    def drop(self, job):
        self.r.delete(self._k("job", job), self._k("key", job))
        self.r.zrem(PREFIX + "queue", job)

    def set_key(self, job, h):
        self.r.set(self._k("key", job), h, ex=TTL_S)

    def get_key(self, job):
        return self.r.get(self._k("key", job))

    def queue(self):
        jobs = self.r.zrange(PREFIX + "queue", 0, -1)
        live = []
        for j in jobs:                               # drop entries whose job expired or died with its engine
            st = self.get(j)
            if st and st.get("state") in ("queued", "running") and not is_stale(st):
                live.append(j)
            else:
                self.r.zrem(PREFIX + "queue", j)
        return live

    def _async(self):
        if self._aclient is None:
            self._aclient = self._aredis.Redis.from_url(self._url, decode_responses=True)
        return self._aclient

    async def subscribe(self, job, timeout):
        ps = self._async().pubsub()
        await ps.subscribe(self._k("job", job))
        yield ""
        try:
            while True:
                m = await ps.get_message(ignore_subscribe_messages=True, timeout=timeout)
                yield m["data"] if m else None
        finally:
            try:
                await ps.unsubscribe()
                await ps.aclose()
            except Exception:
                pass


def make_store():
    url = os.environ.get("REDIS_URL", "").strip()
    if not url:
        return MemoryStore()
    try:
        s = RedisStore(url)
        s.r.ping()
        print("job store: redis")
        return s
    except Exception as e:                           # never take the engine down because Redis is unreachable
        print("job store: redis unavailable ({}), using memory".format(type(e).__name__))
        return MemoryStore()
