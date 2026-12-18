import pytest

from healthrag import Settings


def test_defaults():
    s = Settings()
    assert (s.chunk_size, s.chunk_overlap, s.max_hops, s.cache_threshold) == (500, 50, 2, 0.94)


@pytest.mark.parametrize("bad", [
    {"chunk_size": 0}, {"chunk_overlap": 500}, {"max_hops": 0}, {"max_hops": 4},
    {"cache_threshold": 0.0}, {"cache_threshold": 1.5}, {"top_k_edges": 0},
])
def test_invalid_values_rejected(bad):
    with pytest.raises(ValueError):
        Settings(**bad)


def test_env_override(monkeypatch):
    monkeypatch.setenv("HEALTHRAG_MAX_HOPS", "3")
    monkeypatch.setenv("HEALTHRAG_CACHE_THRESHOLD", "0.9")
    s = Settings.from_env()
    assert s.max_hops == 3 and s.cache_threshold == 0.9 and s.chunk_size == 500
