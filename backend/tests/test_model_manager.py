import asyncio
import importlib
import json
from pathlib import Path

import pytest
from novelcast.config import Settings
from novelcast.model_manager import ModelManager


def test_required_model_files_prevent_partial_snapshot_from_being_installed(
    tmp_path: Path,
) -> None:
    model = {
        "required_files": [
            "language_model.safetensors",
            "rvq_depth_decoder.safetensors",
            "transformer.safetensors",
            "condition_encoder.safetensors",
            "vocoder.safetensors",
        ]
    }
    (tmp_path / "language_model.safetensors").touch()
    (tmp_path / "rvq_depth_decoder.safetensors").touch()
    (tmp_path / "condition_encoder.safetensors").touch()
    (tmp_path / "vocoder.safetensors").touch()

    assert not ModelManager._snapshot_complete(model, tmp_path)

    (tmp_path / "transformer.safetensors").touch()
    assert ModelManager._snapshot_complete(model, tmp_path)


def test_generic_snapshot_needs_config_and_weights(tmp_path: Path) -> None:
    model: dict[str, object] = {}
    (tmp_path / "config.json").touch()
    assert not ModelManager._snapshot_complete(model, tmp_path)

    (tmp_path / "model.safetensors").touch()
    assert ModelManager._snapshot_complete(model, tmp_path)


def test_modelscope_source_snapshot_uses_declared_conversion_inputs(tmp_path: Path) -> None:
    model = {"modelscope_required_files": ["last_best_checkpoint.pt"]}

    assert not ModelManager._source_snapshot_complete(model, tmp_path)

    (tmp_path / "last_best_checkpoint.pt").touch()
    assert ModelManager._source_snapshot_complete(model, tmp_path)


def test_domestic_only_model_never_falls_back_to_huggingface(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = {
        "id": "domestic-only",
        "repository": "upstream/model",
        "modelscope_repository": "mirror/model",
        "revision": "pinned",
        "required_files": ["config.json", "model.safetensors"],
        "allow_huggingface_fallback": False,
    }
    catalog = tmp_path / "catalog.json"
    catalog.write_text(json.dumps({"models": [model]}), "utf-8")
    manager = ModelManager(
        Settings(data_dir=tmp_path / "data", model_catalog=catalog)
    )

    modelscope_download = importlib.import_module(
        "modelscope_hub.compat.snapshot_download"
    )

    def fail_modelscope(**_: object) -> str:
        raise RuntimeError("mirror unavailable")

    def fail_huggingface(**_: object) -> str:
        pytest.fail("Hugging Face fallback must stay disabled")

    monkeypatch.setattr(modelscope_download, "snapshot_download", fail_modelscope)
    monkeypatch.setattr("novelcast.model_manager.snapshot_download", fail_huggingface)

    asyncio.run(manager._download(model, None))

    assert manager._states["domestic-only"]["state"] == "failed"
    assert "ModelScope" in manager._states["domestic-only"]["error"]
