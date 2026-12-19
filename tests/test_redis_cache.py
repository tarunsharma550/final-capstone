import fakeredis

from healthrag import Settings
from healthrag.cache import SemanticCache
from healthrag.rediscache import RedisSemanticCache, get_cache


def test_hit_miss_and_json_roundtrip():
    c = RedisSemanticCache(fakeredis.FakeRedis(), 0.94)
    c.put("Which drugs interact with Zorvex?", {"answer": "x", "n": [1, 2]})
    assert c.get("Which drugs interact with Zorvex?") == {"answer": "x", "n": [1, 2]}
    assert c.get("Which drugs interact with Lumarin?") is None
    assert (c.hits, c.misses) == (1, 1)


def test_entries_expire():
    r = fakeredis.FakeRedis()
    c = RedisSemanticCache(r, 0.94, ttl_seconds=60)
    c.put("q one", {"a": 1})
    (key,) = list(r.scan_iter("healthrag:cache:*"))
    assert 0 < r.ttl(key) <= 60


def test_shared_between_clients():
    server = fakeredis.FakeServer()
    RedisSemanticCache(fakeredis.FakeRedis(server=server)).put("q one", {"a": 1})
    assert RedisSemanticCache(fakeredis.FakeRedis(server=server)).get("q one") == {"a": 1}


def test_get_cache_defaults_to_memory(monkeypatch):
    monkeypatch.delenv("REDIS_URL", raising=False)
    assert isinstance(get_cache(Settings()), SemanticCache)


def test_get_cache_falls_back_when_redis_unreachable(monkeypatch):
    monkeypatch.setenv("REDIS_URL", "redis://127.0.0.1:1/0")
    assert isinstance(get_cache(Settings()), SemanticCache)
