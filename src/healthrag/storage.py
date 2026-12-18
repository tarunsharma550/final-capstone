"""Artifact storage: Azure Blob Storage when configured, local files otherwise."""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any, Protocol

log = logging.getLogger(__name__)


class Store(Protocol):
    def write_json(self, name: str, obj: Any) -> None: ...
    def read_json(self, name: str) -> Any: ...


class LocalStore:
    def __init__(self, root: str | Path = "artifacts") -> None:
        self.root = Path(root)

    def write_json(self, name: str, obj: Any) -> None:
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(obj, indent=2, sort_keys=True))

    def read_json(self, name: str) -> Any:
        return json.loads((self.root / name).read_text())


class AzureBlobStore:
    """Stores JSON blobs in one container. Requires `pip install azure-storage-blob`."""

    def __init__(self, connection_string: str, container: str = "healthrag") -> None:
        from azure.storage.blob import BlobServiceClient  # imported lazily: optional dependency

        service = BlobServiceClient.from_connection_string(connection_string)
        self._container = service.get_container_client(container)
        if not self._container.exists():
            self._container.create_container()

    def write_json(self, name: str, obj: Any) -> None:
        self._container.upload_blob(name, json.dumps(obj, indent=2, sort_keys=True), overwrite=True)

    def read_json(self, name: str) -> Any:
        return json.loads(self._container.download_blob(name).readall())


def get_store(local_root: str | Path = "artifacts") -> Store:
    """Use Azure if AZURE_STORAGE_CONNECTION_STRING is set and the SDK is installed."""
    conn = os.environ.get("AZURE_STORAGE_CONNECTION_STRING")
    if conn:
        try:
            return AzureBlobStore(conn, os.environ.get("AZURE_STORAGE_CONTAINER", "healthrag"))
        except ImportError:
            log.warning("AZURE_STORAGE_CONNECTION_STRING is set but azure-storage-blob is not "
                        "installed; using local storage")
    return LocalStore(local_root)
