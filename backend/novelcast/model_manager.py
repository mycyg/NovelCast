from __future__ import annotations

import asyncio
import json
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any

from huggingface_hub import scan_cache_dir, snapshot_download

from .config import Settings

ALIYUN_PYPI_INDEX = "https://mirrors.aliyun.com/pypi/simple/"
MOSSFORMER_CONVERTER = "convert-mossformer2-modelscope.py"


class ModelManager:
    def __init__(self, settings: Settings):
        self.settings = settings
        catalog_path = settings.model_catalog
        if not catalog_path.is_absolute():
            catalog_path = Path.cwd() / catalog_path
        self.catalog_path = catalog_path
        self.root = settings.data_dir / "models"
        self.root.mkdir(parents=True, exist_ok=True)
        self._tasks: dict[str, asyncio.Task[None]] = {}
        self._states: dict[str, dict[str, Any]] = {}
        self._accepted_path = self.root / "accepted-licenses.json"

    def catalog(self) -> list[dict[str, Any]]:
        data = json.loads(self.catalog_path.read_text("utf-8"))
        accepted = self._accepted()
        cached = self._cached_snapshots(data["models"])
        result: list[dict[str, Any]] = []
        for item in data["models"]:
            directory = self.root / item["id"] / item["revision"]
            state = self._states.get(item["id"], {})
            cached_path = cached.get((item["repository"], item["revision"]))
            if cached_path and not self._runtime_complete(item, directory):
                cached_path = None
            managed_path_file = directory / ".snapshot-path"
            managed_path = (
                Path(managed_path_file.read_text("utf-8")) if managed_path_file.is_file() else None
            )
            install_path = cached_path or (
                managed_path
                if managed_path
                and self._snapshot_complete(item, managed_path)
                and self._runtime_complete(item, directory)
                else None
            )
            source_marker = directory / ".download-source"
            persisted_source = (
                source_marker.read_text("utf-8").strip() if source_marker.is_file() else None
            )
            revision_marker = directory / ".resolved-revision"
            persisted_revision = (
                revision_marker.read_text("utf-8").strip()
                if revision_marker.is_file()
                else None
            )
            inferred_source = (
                "modelscope"
                if install_path and "/.cache/modelscope/" in str(install_path)
                else None
            )
            result.append(
                {
                    **item,
                    "installed": install_path is not None,
                    "install_path": str(install_path) if install_path else None,
                    "license_accepted": item["id"] in accepted,
                    "state": state.get("state", "installed" if install_path else "available"),
                    "error": state.get("error"),
                    "download_source": state.get("download_source")
                    or persisted_source
                    or inferred_source,
                    "resolved_revision": state.get("resolved_revision") or persisted_revision,
                }
            )
        return result

    def accept_license(self, model_id: str) -> None:
        self.get(model_id)
        accepted = self._accepted()
        accepted.add(model_id)
        self._accepted_path.write_text(
            json.dumps(sorted(accepted), ensure_ascii=False, indent=2), "utf-8"
        )

    def install(self, model_id: str, *, token: str | None = None) -> dict[str, Any]:
        model = self.get(model_id)
        if model_id not in self._accepted():
            raise ValueError("Accept the upstream model license before installation")
        existing = self._tasks.get(model_id)
        if existing and not existing.done():
            return self._states[model_id]
        self._states[model_id] = {"state": "downloading", "error": None}
        self._tasks[model_id] = asyncio.create_task(
            self._download(model, token), name=f"model-download:{model_id}"
        )
        return self._states[model_id]

    async def _download(self, model: dict[str, Any], token: str | None) -> None:
        model_id = model["id"]
        directory = self.root / model_id / model["revision"]
        directory.mkdir(parents=True, exist_ok=True)
        try:
            resolved: str | None = None
            source: str | None = None
            failures: list[str] = []
            mirror_repository = model.get("modelscope_repository")
            if mirror_repository:
                try:
                    from modelscope_hub.compat.snapshot_download import (
                        snapshot_download as modelscope_snapshot_download,
                    )

                    resolved = await asyncio.to_thread(
                        modelscope_snapshot_download,
                        model_id=mirror_repository,
                        revision=model.get("modelscope_revision", "master"),
                        allow_patterns=model.get(
                            "modelscope_download_patterns", model.get("download_patterns")
                        ),
                        max_workers=4,
                    )
                    mirror_snapshot = Path(resolved)
                    if model.get("modelscope_transform"):
                        if not self._source_snapshot_complete(model, mirror_snapshot):
                            raise RuntimeError("ModelScope source snapshot is incomplete")
                        await asyncio.to_thread(
                            self._transform_modelscope_snapshot,
                            model,
                            mirror_snapshot,
                            directory,
                        )
                        resolved = str(directory)
                    elif not self._snapshot_complete(model, mirror_snapshot):
                        raise RuntimeError("mirror snapshot is incomplete")
                    source = "modelscope"
                except Exception as error:
                    resolved = None
                    failures.append(f"ModelScope: {type(error).__name__}: {error}")
            if resolved is None and model.get("allow_huggingface_fallback", True):
                try:
                    resolved = await asyncio.to_thread(
                        snapshot_download,
                        repo_id=model["repository"],
                        revision=model["revision"],
                        token=token,
                        allow_patterns=model.get("download_patterns"),
                        max_workers=4,
                    )
                    if not self._snapshot_complete(model, Path(resolved)):
                        raise RuntimeError("downloaded snapshot is incomplete")
                    source = "huggingface"
                except Exception as error:
                    resolved = None
                    failures.append(f"huggingface: {type(error).__name__}")
            if resolved is None:
                raise RuntimeError("; ".join(failures) or "No download source succeeded")
            if model.get("runtime_repository"):
                await asyncio.to_thread(self._install_runtime, model, directory, Path(resolved))
            (directory / ".snapshot-path").write_text(str(resolved), "utf-8")
            revision_file = directory / ".resolved-revision"
            resolved_revision = model.get("converted_revision", model["revision"])
            revision_file.write_text(resolved_revision, "utf-8")
            (directory / ".download-source").write_text(str(source), "utf-8")
            self._states[model_id] = {
                "state": "installed",
                "error": None,
                "download_source": source,
                "resolved_revision": resolved_revision,
            }
        except Exception as error:
            self._states[model_id] = {
                "state": "failed",
                "error": f"{type(error).__name__}: {error}",
            }

    def remove(self, model_id: str, *, confirmed: bool) -> None:
        if not confirmed:
            raise ValueError("Desktop confirmation is required before removing model files")
        model = self.get(model_id)
        target = self.root / model_id / model["revision"]
        if target.exists():
            shutil.rmtree(target)
        self._states[model_id] = {"state": "available", "error": None}

    def get(self, model_id: str) -> dict[str, Any]:
        for model in json.loads(self.catalog_path.read_text("utf-8"))["models"]:
            if model["id"] == model_id:
                return model
        raise KeyError(model_id)

    def _accepted(self) -> set[str]:
        if not self._accepted_path.exists():
            return set()
        return set(json.loads(self._accepted_path.read_text("utf-8")))

    @staticmethod
    def _cached_snapshots(models: list[dict[str, Any]]) -> dict[tuple[str, str], Path]:
        expected = {(model["repository"], model["revision"]): model for model in models}
        try:
            cache = scan_cache_dir()
        except Exception:
            cache = None
        snapshots: dict[tuple[str, str], Path] = {}
        if cache is not None:
            for repo in cache.repos:
                for revision in repo.revisions:
                    key = (repo.repo_id, revision.commit_hash)
                    model = expected.get(key)
                    snapshot_path = Path(revision.snapshot_path)
                    if model and ModelManager._snapshot_complete(model, snapshot_path):
                        snapshots[key] = snapshot_path
        modelscope_root = Path.home() / ".cache/modelscope/models"
        for model in models:
            repository = model.get("modelscope_repository", model["repository"])
            candidate = modelscope_root / repository.replace("/", "--") / "snapshots/master"
            if ModelManager._snapshot_complete(model, candidate):
                snapshots[(model["repository"], model["revision"])] = candidate
        return snapshots

    @staticmethod
    def _snapshot_complete(model: dict[str, Any], path: Path) -> bool:
        if not path.is_dir():
            return False
        required = model.get("required_files", [])
        if required:
            return all((path / relative).is_file() for relative in required)
        has_config = (path / "config.json").is_file() or (path / "hyperparams.yaml").is_file()
        has_weights = (path / "model.safetensors").is_file() or any(
            any(path.glob(pattern)) for pattern in ("*.safetensors", "*.ckpt", "*.npz")
        )
        return has_config and has_weights

    @staticmethod
    def _source_snapshot_complete(model: dict[str, Any], path: Path) -> bool:
        if not path.is_dir():
            return False
        required = model.get("modelscope_required_files", [])
        return bool(required) and all((path / relative).is_file() for relative in required)

    def _transform_modelscope_snapshot(
        self,
        model: dict[str, Any],
        snapshot_path: Path,
        directory: Path,
    ) -> None:
        transform = model.get("modelscope_transform")
        if transform != "mossformer2-se-mlx-fp16":
            raise ValueError(f"unsupported ModelScope transform: {transform}")

        converter = self.catalog_path.parent.parent / "scripts" / MOSSFORMER_CONVERTER
        if not converter.is_file():
            raise RuntimeError("MossFormer2 converter resource is missing")

        source_files = model.get("modelscope_required_files", [])
        if source_files != ["last_best_checkpoint.pt"]:
            raise RuntimeError("unexpected MossFormer2 source file declaration")
        checkpoint = snapshot_path / source_files[0]

        runtime = self.root / ".conversion-runtimes" / "mossformer2-se"
        python = runtime / ".venv/bin/python"
        uv = os.environ.get("NOVELCAST_UV_BIN") or shutil.which("uv")
        if uv is None:
            raise RuntimeError("uv is required for the isolated model converter")
        if not python.is_file():
            system_python = os.environ.get("NOVELCAST_CONVERTER_PYTHON")
            if not system_python:
                candidates = [Path("/usr/bin/python3")]
                discovered = shutil.which("python3")
                if discovered:
                    candidates.append(Path(discovered))
                system_python = next(
                    (str(candidate) for candidate in candidates if candidate.is_file()), None
                )
            if not system_python:
                raise RuntimeError(
                    "Python 3.9 or newer is required for the domestic-only model conversion"
                )
            self._run_checked(
                [system_python, "-c", "import sys; assert sys.version_info >= (3, 9)"],
                timeout=30,
            )
            runtime.mkdir(parents=True, exist_ok=True)
            self._run_checked(
                [uv, "venv", str(runtime / ".venv"), "--python", system_python], timeout=300
            )

        try:
            self._run_checked(
                [str(python), "-c", "import safetensors, torch"], timeout=30
            )
        except RuntimeError:
            self._run_checked(
                [
                    uv,
                    "pip",
                    "install",
                    "--python",
                    str(python),
                    "torch==2.4.1",
                    "safetensors==0.5.3",
                ],
                env={**os.environ, "UV_DEFAULT_INDEX": ALIYUN_PYPI_INDEX},
                timeout=900,
            )

        self._run_checked(
            [
                str(python),
                str(converter),
                str(checkpoint),
                str(directory),
                "--precision",
                "fp16",
                "--force",
            ],
            timeout=900,
        )
        if not self._snapshot_complete(model, directory):
            raise RuntimeError("converted MLX snapshot is incomplete")

    @staticmethod
    def _runtime_complete(model: dict[str, Any], directory: Path) -> bool:
        if not model.get("runtime_repository"):
            return True
        marker = directory / ".runtime-path"
        if not marker.is_file():
            return False
        runtime = Path(marker.read_text("utf-8"))
        runtime_path = runtime / str(model.get("runtime_path", ""))
        python = runtime_path / ".venv/bin/python"
        revision = runtime / ".runtime-revision"
        return (
            (runtime_path / "scripts/sa3_mlx.py").is_file()
            and python.is_file()
            and revision.is_file()
            and revision.read_text("utf-8").strip() == model.get("runtime_revision")
        )

    def _install_runtime(self, model: dict[str, Any], directory: Path, snapshot_path: Path) -> None:
        runtime = directory / "runtime"
        runtime_revision = str(model["runtime_revision"])
        runtime_subpath = str(model.get("runtime_path", ""))
        runtime_path = runtime / runtime_subpath
        if not (runtime_path / "scripts/sa3_mlx.py").is_file():
            if runtime.exists():
                shutil.rmtree(runtime)
            runtime.mkdir(parents=True)
            self._run_checked(["git", "init", "--quiet", str(runtime)])
            self._run_checked(["git", "-C", str(runtime), "sparse-checkout", "init", "--cone"])
            self._run_checked(
                ["git", "-C", str(runtime), "sparse-checkout", "set", runtime_subpath]
            )
            repositories = [
                value
                for value in (
                    model.get("runtime_mirror_repository"),
                    model.get("runtime_repository"),
                )
                if value
            ]
            failures: list[str] = []
            fetched = False
            for index, repository in enumerate(repositories):
                try:
                    remote_command = "add" if index == 0 else "set-url"
                    self._run_checked(
                        [
                            "git",
                            "-C",
                            str(runtime),
                            "remote",
                            remote_command,
                            "origin",
                            str(repository),
                        ]
                    )
                    self._run_checked(
                        [
                            "git",
                            "-C",
                            str(runtime),
                            "fetch",
                            "--quiet",
                            "--depth",
                            "1",
                            "--filter=blob:none",
                            "--no-tags",
                            "origin",
                            runtime_revision,
                        ],
                        timeout=900,
                    )
                    fetched = True
                    break
                except RuntimeError as error:
                    failures.append(f"{repository}: {error}")
            if not fetched:
                raise RuntimeError("; ".join(failures))
            self._run_checked(
                ["git", "-C", str(runtime), "checkout", "--quiet", "--detach", "FETCH_HEAD"]
            )
        (runtime / ".runtime-revision").write_text(runtime_revision, "utf-8")

        weights_dir = runtime_path / "models/mlx"
        weights_dir.mkdir(parents=True, exist_ok=True)
        for relative in model.get("required_files", []):
            source = snapshot_path / relative
            target = weights_dir / Path(relative).name
            if target.exists() or target.is_symlink():
                target.unlink()
            target.symlink_to(source)

        python = runtime_path / ".venv/bin/python"
        if not python.is_file():
            uv = os.environ.get("NOVELCAST_UV_BIN") or shutil.which("uv")
            if uv is None:
                raise RuntimeError("uv is required to create the isolated Stable Audio runtime")
            self._run_checked(
                [uv, "venv", str(runtime_path / ".venv"), "--python", "3.12"], timeout=300
            )
            install = [
                uv,
                "pip",
                "install",
                "--python",
                str(python),
                "-r",
                str(runtime_path / "requirements.txt"),
            ]
            mirror_env = {**os.environ, "UV_DEFAULT_INDEX": ALIYUN_PYPI_INDEX}
            try:
                self._run_checked(install, env=mirror_env, timeout=900)
            except RuntimeError:
                self._run_checked(install, timeout=900)
        (directory / ".runtime-path").write_text(str(runtime), "utf-8")

    @staticmethod
    def _run_checked(
        args: list[str],
        *,
        env: dict[str, str] | None = None,
        timeout: int = 120,
    ) -> None:
        result = subprocess.run(
            args,
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
            timeout=timeout,
            check=False,
        )
        if result.returncode:
            message = result.stderr.strip().splitlines()[-1] if result.stderr.strip() else "failed"
            raise RuntimeError(f"{Path(args[0]).name}: {message[:300]}")
