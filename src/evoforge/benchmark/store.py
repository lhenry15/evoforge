"""Persistence for immutable living-benchmark snapshots."""

from __future__ import annotations

import os
import re
import uuid
from pathlib import Path

from evoforge.benchmark.schema import BenchmarkEpisode, LivingBenchmarkVersion
from evoforge.data.registry import DataRegistry


class LivingBenchmarkStore:
    """Store snapshots and register their lineage in the shared data registry."""

    def __init__(self, storage_path: str | Path) -> None:
        self._base_path = Path(storage_path)
        self._base_path.mkdir(parents=True, exist_ok=True)
        self._registry = DataRegistry(str(self._base_path / "registry"))

    def save(self, benchmark: LivingBenchmarkVersion) -> str:
        versions = self.list_versions(benchmark.agent_name)
        if benchmark.version in versions:
            raise ValueError(
                f"Living benchmark v{benchmark.version} already exists for "
                f"{benchmark.agent_name}."
            )
        agent_dir = (
            self._base_path
            / "benchmarks"
            / self._agent_path(benchmark.agent_name)
        )
        agent_dir.mkdir(parents=True, exist_ok=True)
        snapshot = agent_dir / f"v{benchmark.version}.json"
        temporary = agent_dir / (
            f".v{benchmark.version}.{uuid.uuid4().hex}.tmp"
        )
        temporary.write_text(
            benchmark.model_dump_json(indent=2),
            encoding="utf-8",
        )
        try:
            # Hard-link creation is atomic and refuses to overwrite an immutable
            # snapshot that another process created concurrently.
            os.link(temporary, snapshot)
        except FileExistsError as exc:
            raise ValueError(
                f"Living benchmark v{benchmark.version} already exists for "
                f"{benchmark.agent_name}."
            ) from exc
        finally:
            temporary.unlink(missing_ok=True)

        key = str(snapshot.relative_to(self._base_path))
        self._registry.commit(
            name="living_benchmark",
            agent_name=benchmark.agent_name,
            artifact_type="benchmark",
            n_items=(
                len(benchmark.active_cases)
                + len(benchmark.training_examples)
            ),
            generation_method="curriculum",
            file_path=key,
            metadata={
                "benchmark_id": benchmark.benchmark_id,
                "curriculum_level": benchmark.curriculum_level,
                "probe_cases": len(benchmark.probe_cases),
                "eval_cases": len(benchmark.eval_cases),
                "replay_cases": len(benchmark.replay_cases),
                "regression_cases": len(benchmark.regression_cases),
                "training_examples": len(benchmark.training_examples),
                "parent_version": benchmark.parent_version,
            },
        )
        return key

    def save_episodes(
        self,
        benchmark: LivingBenchmarkVersion,
        pool_name: str,
        episodes: list[BenchmarkEpisode],
    ) -> str:
        """Persist one channel-style labeled conversation per JSONL line."""

        path = self.episode_dataset_path(
            benchmark.agent_name,
            benchmark.version,
            pool_name,
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            raise ValueError(
                f"Living benchmark episode dataset already exists: {path.name}."
            )
        temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
        temporary.write_text(
            "".join(
                f"{episode.model_dump_json()}\n"
                for episode in episodes
            ),
            encoding="utf-8",
        )
        try:
            os.link(temporary, path)
        except FileExistsError as exc:
            raise ValueError(
                f"Living benchmark episode dataset already exists: {path.name}."
            ) from exc
        finally:
            temporary.unlink(missing_ok=True)
        return str(path.relative_to(self._base_path))

    def load(self, agent_name: str, version: int) -> LivingBenchmarkVersion:
        path = (
            self._base_path
            / "benchmarks"
            / self._agent_path(agent_name)
            / f"v{version}.json"
        )
        if not path.exists():
            raise FileNotFoundError(
                f"No living benchmark v{version} for {agent_name}."
            )
        return LivingBenchmarkVersion.model_validate_json(
            path.read_text(encoding="utf-8")
        )

    def latest(self, agent_name: str) -> LivingBenchmarkVersion | None:
        versions = self.list_versions(agent_name)
        return self.load(agent_name, versions[-1]) if versions else None

    def history(self, agent_name: str) -> list[LivingBenchmarkVersion]:
        return [self.load(agent_name, version) for version in self.list_versions(agent_name)]

    def list_versions(self, agent_name: str) -> list[int]:
        agent_dir = (
            self._base_path
            / "benchmarks"
            / self._agent_path(agent_name)
        )
        if not agent_dir.exists():
            return []
        versions: list[int] = []
        for path in agent_dir.glob("v*.json"):
            match = re.fullmatch(r"v(\d+)\.json", path.name)
            if match:
                versions.append(int(match.group(1)))
        return sorted(set(versions))

    def episode_dataset_path(
        self,
        agent_name: str,
        version: int,
        pool_name: str,
    ) -> Path:
        return (
            self._base_path
            / "benchmarks"
            / self._agent_path(agent_name)
            / f"v{version}-{pool_name}.jsonl"
        )

    @staticmethod
    def _agent_path(agent_name: str) -> str:
        safe = re.sub(r"[^a-zA-Z0-9_.-]+", "-", agent_name).strip(".-")
        if not safe:
            raise ValueError("agent_name must contain at least one safe character")
        return safe
