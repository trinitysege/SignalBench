import pytest

from signalbench import api
from signalbench.storage import RunStore


@pytest.fixture(autouse=True)
def isolated_signalbench_store(tmp_path, monkeypatch):
    monkeypatch.setattr(api, "_store", RunStore(tmp_path / "api-test.sqlite3"))
