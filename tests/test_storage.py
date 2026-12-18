import builtins

from healthrag.storage import AzureBlobStore, LocalStore, get_store


def test_local_roundtrip(tmp_path):
    s = LocalStore(tmp_path)
    s.write_json("graph/x.json", {"a": [1, 2]})
    assert s.read_json("graph/x.json") == {"a": [1, 2]}


def test_local_used_when_azure_not_configured(monkeypatch, tmp_path):
    monkeypatch.delenv("AZURE_STORAGE_CONNECTION_STRING", raising=False)
    assert isinstance(get_store(tmp_path), LocalStore)


def test_falls_back_to_local_when_sdk_missing(monkeypatch, tmp_path):
    monkeypatch.setenv("AZURE_STORAGE_CONNECTION_STRING", "UseDevelopmentStorage=true")
    real_import = builtins.__import__

    def fake_import(name, *a, **k):
        if name.startswith("azure"):
            raise ImportError(name)
        return real_import(name, *a, **k)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    assert isinstance(get_store(tmp_path), LocalStore)


def test_azure_store_uses_blob_container(monkeypatch):
    """Exercises AzureBlobStore against a stub container; no real Azure account is touched."""
    import sys, types

    blobs = {}

    class Download:
        def __init__(self, data): self.data = data
        def readall(self): return self.data

    class Container:
        def exists(self): return True
        def upload_blob(self, name, data, overwrite=False): blobs[name] = data
        def download_blob(self, name): return Download(blobs[name])

    class Service:
        @classmethod
        def from_connection_string(cls, conn): return cls()
        def get_container_client(self, name): return Container()

    mod = types.ModuleType("azure.storage.blob"); mod.BlobServiceClient = Service
    for name in ("azure", "azure.storage"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, "azure.storage.blob", mod)

    s = AzureBlobStore("conn")
    s.write_json("graph/x.json", {"ok": True})
    assert s.read_json("graph/x.json") == {"ok": True}
