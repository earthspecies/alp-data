from pathlib import Path
from unittest.mock import Mock

import pytest
import yaml
from fsspec.implementations.memory import MemoryFileSystem

from alp_data.io import read_yaml, write_utils, write_yaml


def test_write_yaml_round_trips_config(tmp_path):
    fixture = Path(__file__).resolve().parents[1] / "samples" / "test_collection_config.yml"
    data = read_yaml(fixture)
    data["notes"] = ["Kuş sesi", {"場所": "森 🐦", "label": None}]
    path = tmp_path / "config.yaml"

    write_yaml(path, data)

    assert read_yaml(path) == data


@pytest.mark.parametrize("data", [{}, [], "", 0, False])
def test_write_yaml_overwrites_with_empty_or_falsey_values(tmp_path, data):
    path = tmp_path / "config.yaml"
    path.write_text("original: value", encoding="utf-8")

    write_yaml(str(path), data)

    loaded = read_yaml(path)
    assert type(loaded) is type(data)
    assert loaded == data


@pytest.mark.parametrize(
    ("data", "error"),
    [(None, ValueError), ({"unsupported": object()}, yaml.representer.RepresenterError)],
)
def test_write_yaml_leaves_existing_file_on_serialization_error(tmp_path, data, error):
    path = tmp_path / "config.yaml"
    original = b"original: value\n"
    path.write_bytes(original)

    with pytest.raises(error):
        write_yaml(path, data)

    assert path.read_bytes() == original


@pytest.mark.parametrize("scheme", ["http", "https"])
def test_write_yaml_rejects_http_paths_without_accessing_filesystem(monkeypatch, scheme):
    def unexpected_filesystem(path):
        pytest.fail(f"Unexpected filesystem access for {path}")

    monkeypatch.setattr(write_utils, "filesystem_from_path", unexpected_filesystem)
    with pytest.raises(NotImplementedError, match=r"HTTP\(S\)"):
        write_yaml(f"{scheme}://example.invalid/config.yaml", {})


def test_write_yaml_normalizes_r2_path_for_filesystem(monkeypatch):
    fs = MemoryFileSystem()
    open_file = Mock(side_effect=fs.open)
    monkeypatch.setattr(fs, "open", open_file)
    monkeypatch.setattr(write_utils, "filesystem_from_path", lambda path: fs)

    write_yaml("r2://bucket/config.yaml", {"label": "Kuş sesi"})

    open_file.assert_any_call("s3://bucket/config.yaml", "wt", encoding="utf-8")


def test_write_yaml_requires_existing_local_parent(tmp_path):
    parent = tmp_path / "missing"

    with pytest.raises(FileNotFoundError):
        write_yaml(parent / "config.yaml", {})

    assert not parent.exists()
