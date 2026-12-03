from __future__ import annotations

from pathlib import Path

import pytest

huggingface_hub = pytest.importorskip("huggingface_hub")

from scripts.download_model_zoo import (
    RUNTIME_ASSET_PATTERNS,
    _already_cached,
    _runtime_allow_patterns,
    _snapshot_runtime_ready,
)


def _write_runtime_metadata(snapshot: Path) -> None:
    for filename in (
        "config.json",
        "preprocessor_config.json",
        "tokenizer_config.json",
        "tokenizer.json",
    ):
        (snapshot / filename).write_text("{}", encoding="utf-8")


def test_runtime_allow_patterns_prefers_safetensors() -> None:
    patterns = _runtime_allow_patterns(
        [
            "config.json",
            "flax_model.msgpack",
            "model.safetensors",
            "pytorch_model.bin",
            "tf_model.h5",
        ]
    )

    assert patterns[: len(RUNTIME_ASSET_PATTERNS)] == list(RUNTIME_ASSET_PATTERNS)
    assert "model.safetensors" in patterns
    assert "pytorch_model.bin" not in patterns
    assert "flax_model.msgpack" not in patterns
    assert "tf_model.h5" not in patterns


def test_runtime_allow_patterns_falls_back_to_sharded_pytorch_bin() -> None:
    patterns = _runtime_allow_patterns(
        [
            "config.json",
            "pytorch_model-00002-of-00002.bin",
            "pytorch_model-00001-of-00002.bin",
            "pytorch_model.bin.index.json",
        ]
    )

    assert patterns[-2:] == [
        "pytorch_model-00001-of-00002.bin",
        "pytorch_model-00002-of-00002.bin",
    ]
    assert "*.json" in patterns


def test_runtime_allow_patterns_rejects_repository_without_runtime_weights() -> None:
    with pytest.raises(RuntimeError, match="no safetensors or PyTorch BIN"):
        _runtime_allow_patterns(["config.json", "flax_model.msgpack"])


def test_snapshot_runtime_ready_requires_every_indexed_shard(tmp_path: Path) -> None:
    snapshot = tmp_path / "snapshot"
    snapshot.mkdir()
    _write_runtime_metadata(snapshot)
    (snapshot / "model.safetensors.index.json").write_text(
        '{"weight_map":{"a":"model-00001-of-00002.safetensors",'
        '"b":"model-00002-of-00002.safetensors"}}',
        encoding="utf-8",
    )
    (snapshot / "model-00001-of-00002.safetensors").write_bytes(b"one")

    assert not _snapshot_runtime_ready(snapshot)

    (snapshot / "model-00002-of-00002.safetensors").write_bytes(b"two")
    assert _snapshot_runtime_ready(snapshot)


def test_offline_cache_accepts_intentionally_filtered_snapshot(tmp_path: Path) -> None:
    repo_root = tmp_path / "models--example--model"
    snapshot = repo_root / "snapshots" / "revision"
    snapshot.mkdir(parents=True)
    (repo_root / "refs").mkdir()
    (repo_root / "refs" / "main").write_text("revision\n", encoding="utf-8")
    _write_runtime_metadata(snapshot)
    (snapshot / "model.safetensors").write_bytes(b"weights")

    assert _already_cached("example/model", tmp_path)
