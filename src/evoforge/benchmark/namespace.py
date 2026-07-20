"""SDK namespace for iterative living-benchmark updates."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Optional

if TYPE_CHECKING:
    from evoforge.core.sdk import FoundrySDK

from evoforge.benchmark.builder import LivingBenchmarkBuilder
from evoforge.benchmark.correction import EpisodeTrainingConverter
from evoforge.benchmark.execution import (
    ExperimentManifest,
    ExperimentRunSummary,
    ResumableExperimentRunner,
)
from evoforge.benchmark.frontier import (
    CapabilityFrontier,
    FrontierAnalysis,
    SemanticOutcomeResolver,
    observations_from_eval_runs,
)
from evoforge.benchmark.schema import (
    BenchmarkEpisode,
    BenchmarkSplit,
    BenchmarkCurriculumConfig,
    BenchmarkValidationCriteria,
    BenchmarkValidationObservation,
    BenchmarkValidationReport,
    LivingBenchmarkRun,
    LivingBenchmarkVersion,
)
from evoforge.benchmark.store import LivingBenchmarkStore
from evoforge.benchmark.validation import LivingBenchmarkValidator
from evoforge.core.types import EvalCase, EvalRunResult
from evoforge.eval.interactive import (
    EpisodeActor,
    EpisodeEnvironment,
    OutcomeOracle,
    ScenarioPlan,
)
from evoforge.mining.schema import MiningResult
from evoforge.synthesis.pipeline import LabeledDataset
from evoforge.synthesis.conversation import SimTranscript
from evoforge.synthesis.schema import SynthFormat
from evoforge.trace.schema import FailureMode


class BenchmarkNamespace:
    """Build, version, and evaluate production-derived living benchmarks."""

    def __init__(self, sdk: "FoundrySDK") -> None:
        self._sdk = sdk
        self._store = LivingBenchmarkStore(sdk.config.storage.path)

    def update(
        self,
        agent_name: str,
        pool: Any,
        mining_result: Optional[MiningResult] = None,
        config: Optional[BenchmarkCurriculumConfig] = None,
        tools: Optional[list[Any]] = None,
        system_prompt: str = "",
        judge_pool: Any = None,
        case_validator: Callable[[EvalCase], bool] | None = None,
        persist: bool = True,
    ) -> LivingBenchmarkVersion:
        """Advance each observed failure cluster by the next curriculum stage."""

        mining = mining_result or self._sdk.mine.run(
            agent_name,
            pool=pool,
            persist=True,
        )
        if not mining.clusters:
            raise ValueError(
                f"No mined failure clusters are available for {agent_name}. "
                "Record failing production or evaluation traces first."
            )

        previous = self._store.latest(agent_name)
        next_version = previous.version + 1 if previous else 1
        builder = LivingBenchmarkBuilder(
            pool=pool,
            judge_pool=judge_pool,
            config=config,
            case_validator=case_validator,
        )
        benchmark = builder.build(
            agent_name=agent_name,
            mining_result=mining,
            task_spec=self._sdk.config.task_spec,
            tools=tools,
            system_prompt=system_prompt,
            previous=previous,
            version=next_version,
        )
        if previous and benchmark.metadata.get("new_scenarios", 0) == 0:
            return previous
        if persist:
            self._persist_benchmark(benchmark)
        return benchmark

    def evaluate(
        self,
        agent: Callable[..., Any],
        benchmark: Optional[LivingBenchmarkVersion] = None,
        parallelism: int = 1,
        judge_pool: Any = None,
        persist: bool = True,
    ) -> Any:
        """Evaluate an agent only on the benchmark's held-out cases."""

        selected = benchmark or self.latest(agent.__name__)
        if selected is None:
            raise ValueError(f"No living benchmark exists for {agent.__name__}.")
        return self._evaluate_episodes(
            agent=agent,
            episodes=selected.eval_episodes,
            parallelism=parallelism,
            judge_pool=judge_pool,
            pool_name="heldout",
            benchmark=selected,
            persist=persist,
        )

    def evaluate_probes(
        self,
        agent: Callable[..., Any],
        benchmark: LivingBenchmarkVersion,
        parallelism: int = 1,
        judge_pool: Any = None,
        persist: bool = True,
    ) -> EvalRunResult:
        """Run optimization probes whose failures may become training data."""

        return self._evaluate_episodes(
            agent=agent,
            episodes=benchmark.probe_episodes,
            parallelism=parallelism,
            judge_pool=judge_pool,
            pool_name="probe",
            benchmark=benchmark,
            persist=persist,
        )

    def evaluate_replays(
        self,
        agent: Callable[..., Any],
        benchmark: LivingBenchmarkVersion,
        parallelism: int = 1,
        judge_pool: Any = None,
        persist: bool = True,
    ) -> EvalRunResult:
        """Run known production requests as seen replay evidence."""

        return self._evaluate_episodes(
            agent=agent,
            episodes=benchmark.replay_episodes,
            parallelism=parallelism,
            judge_pool=judge_pool,
            pool_name="replay",
            benchmark=benchmark,
            persist=persist,
        )

    def evaluate_interactive(
        self,
        agent: Callable[..., Any],
        benchmark: LivingBenchmarkVersion,
        actor_factory: Callable[[ScenarioPlan], EpisodeActor],
        environment_factory: Callable[[ScenarioPlan], EpisodeEnvironment],
        oracle_factory: Callable[[ScenarioPlan], OutcomeOracle],
        pool_name: str = "heldout",
        plan_factory: Callable[[BenchmarkEpisode], ScenarioPlan] | None = None,
        parallelism: int = 1,
        persist: bool = True,
    ) -> EvalRunResult:
        """Execute one benchmark pool through a real user-agent-tool loop."""

        pool = self._normalize_pool_name(pool_name)
        episodes = benchmark.episodes(pool)
        make_plan = plan_factory or ScenarioPlan.from_transcript
        plans = [make_plan(episode) for episode in episodes]
        result: EvalRunResult = self._sdk.eval.run_interactive(
            agent=agent,
            plans=plans,
            actor_factory=actor_factory,
            environment_factory=environment_factory,
            oracle_factory=oracle_factory,
            parallelism=parallelism,
        )
        result.metadata.update(
            {
                "living_benchmark": True,
                "benchmark_id": benchmark.benchmark_id,
                "benchmark_version": benchmark.version,
                "curriculum_level": benchmark.curriculum_level,
                "benchmark_pool": pool_name,
                "interactive": True,
                "labeled_episodes": [
                    episode.with_result(case_result).model_dump(mode="json")
                    for episode, case_result in zip(
                        episodes,
                        result.case_results,
                    )
                    if episode.scenario_id == case_result.case_id
                ],
            }
        )
        if persist:
            cases = [episode.to_eval_case() for episode in episodes]
            self._sdk.data.save_eval_result(result)
            self._sdk.trace.record_eval_run(result, cases=cases)
        return result

    def frontier(
        self,
        benchmark: LivingBenchmarkVersion,
        pool_name: str = "heldout",
    ) -> CapabilityFrontier:
        """Build the scenario/mutation graph for one benchmark pool."""

        pool = self._normalize_pool_name(pool_name)
        return CapabilityFrontier.from_benchmark(benchmark, pool=pool)

    def analyze_frontier(
        self,
        benchmark: LivingBenchmarkVersion,
        runs: list[EvalRunResult],
        pool_name: str = "heldout",
        semantic_outcome_resolver: SemanticOutcomeResolver | None = None,
        decision_threshold: float = 0.5,
        frontier_threshold: float = 0.4,
    ) -> FrontierAnalysis:
        """Analyze repeated standard or interactive executions of one pool."""

        graph = self.frontier(benchmark, pool_name=pool_name)
        observations = observations_from_eval_runs(
            runs,
            semantic_outcome_resolver=semantic_outcome_resolver,
        )
        return graph.analyze(
            observations,
            decision_threshold=decision_threshold,
            frontier_threshold=frontier_threshold,
        )

    def run_resumable(
        self,
        manifest: ExperimentManifest,
        output_dir: str | Path,
        max_workers: int = 1,
    ) -> ExperimentRunSummary:
        """Run or resume a frozen long-running experiment manifest."""

        return ResumableExperimentRunner(
            output_dir,
            max_workers=max_workers,
        ).run(manifest)

    def derive_training(
        self,
        benchmark: LivingBenchmarkVersion,
        probe_result: EvalRunResult,
        pool: Any,
        judge_pool: Any = None,
        system_prompt: str = "",
        config: BenchmarkCurriculumConfig | None = None,
        format_overrides: dict[FailureMode, SynthFormat] | None = None,
        response_validator: Callable[[EvalCase, str], bool] | None = None,
        correction_provider: Callable[[EvalCase, str], str] | None = None,
        persist: bool = True,
    ) -> LivingBenchmarkVersion:
        """Convert failed probe episodes into training and seen regressions."""

        if persist:
            latest = self._store.latest(benchmark.agent_name)
            if latest is None or latest.version != benchmark.version:
                raise ValueError(
                    "Cannot derive training from a stale or unpersisted benchmark "
                    f"version: expected latest v{benchmark.version}."
                )

        result_by_id = {
            result.case_id: result for result in probe_result.case_results
        }
        executed_probe_cases = [
            (
                episode.with_result(result_by_id[episode.scenario_id])
                .to_eval_case()
                if episode.scenario_id in result_by_id
                else episode.to_eval_case()
            )
            for episode in benchmark.probe_episodes
        ]
        conversion = EpisodeTrainingConverter(
            pool=pool,
            judge_pool=judge_pool,
            config=config,
            response_validator=response_validator,
            correction_provider=correction_provider,
        ).derive(
            probe_cases=executed_probe_cases,
            probe_result=probe_result,
            scenarios=benchmark.scenarios,
            task_spec=self._sdk.config.task_spec,
            system_prompt=system_prompt,
            existing_training=benchmark.training_examples,
            heldout_cases=benchmark.eval_cases,
            format_overrides=format_overrides,
        )
        if not conversion.accepted:
            return benchmark

        exposed = set(conversion.exposed_case_ids)
        accepted_by_case = {
            str(example.metadata.get("source_case_id")): example
            for example in conversion.accepted
        }
        regression_episodes = list(benchmark.regression_episodes)
        for episode in benchmark.probe_episodes:
            if episode.scenario_id not in exposed:
                continue
            result = result_by_id.get(episode.scenario_id)
            example = accepted_by_case.get(episode.scenario_id)
            if result is None or example is None:
                continue
            regression_episodes.append(
                episode.with_result(result).with_correction(example)
            )

        updated = LivingBenchmarkVersion(
            benchmark_id=benchmark.benchmark_id,
            agent_name=benchmark.agent_name,
            version=benchmark.version + 1,
            parent_version=benchmark.version,
            scenarios=list(benchmark.scenarios),
            training_examples=[
                *benchmark.training_examples,
                *conversion.accepted,
            ],
            probe_episodes=[
                episode
                for episode in benchmark.probe_episodes
                if episode.scenario_id not in exposed
            ],
            eval_episodes=list(benchmark.eval_episodes),
            replay_episodes=list(benchmark.replay_episodes),
            regression_episodes=regression_episodes,
            contamination=conversion.contamination,
            metadata={
                **benchmark.metadata,
                "new_scenarios": 0,
                "new_training_examples": len(conversion.accepted),
                "exposed_probe_case_ids": sorted(exposed),
                "correction_rejected_case_ids": conversion.rejected_case_ids,
                "source_probe_version": benchmark.version,
            },
        )
        if persist:
            self._persist_benchmark(updated)
        return updated

    def run(
        self,
        agent: Callable[..., Any],
        pool: Any,
        config: Optional[BenchmarkCurriculumConfig] = None,
        judge_pool: Any = None,
        case_validator: Callable[[EvalCase], bool] | None = None,
        response_validator: Callable[[EvalCase, str], bool] | None = None,
        correction_provider: Callable[[EvalCase, str], str] | None = None,
        parallelism: int = 1,
        persist: bool = True,
    ) -> LivingBenchmarkRun:
        """Update the benchmark, then evaluate the current agent on held-out cases."""

        agent_config = getattr(agent, "_foundry_agent_config", None)
        benchmark = self.update(
            agent_name=agent.__name__,
            pool=pool,
            config=config,
            tools=getattr(agent, "_foundry_tools", []),
            system_prompt=(
                agent_config.system_prompt
                if agent_config and agent_config.system_prompt
                else ""
            ),
            judge_pool=judge_pool,
            case_validator=case_validator,
            persist=persist,
        )
        probe_result = None
        updated = benchmark
        if benchmark.probe_cases:
            probe_result = self.evaluate_probes(
                agent=agent,
                benchmark=benchmark,
                parallelism=parallelism,
                judge_pool=judge_pool or pool,
                persist=persist,
            )
            updated = self.derive_training(
                benchmark=benchmark,
                probe_result=probe_result,
                pool=pool,
                judge_pool=judge_pool or pool,
                system_prompt=(
                    agent_config.system_prompt
                    if agent_config and agent_config.system_prompt
                    else ""
                ),
                config=config,
                response_validator=response_validator,
                correction_provider=correction_provider,
                persist=persist,
            )
        result = self.evaluate(
            agent=agent,
            benchmark=updated,
            parallelism=parallelism,
            judge_pool=judge_pool or pool,
            persist=persist,
        )
        replay_result = (
            self.evaluate_replays(
                agent=agent,
                benchmark=updated,
                parallelism=parallelism,
                judge_pool=judge_pool or pool,
                persist=persist,
            )
            if updated.replay_cases
            else None
        )
        old_training_ids = {
            example.id for example in benchmark.training_examples
        }
        return LivingBenchmarkRun(
            benchmark=updated,
            eval_result=result,
            replay_result=replay_result,
            probe_result=probe_result,
            new_training_examples=[
                example
                for example in updated.training_examples
                if example.id not in old_training_ids
            ],
        )

    def latest(self, agent_name: str) -> LivingBenchmarkVersion | None:
        return self._store.latest(agent_name)

    def history(self, agent_name: str) -> list[LivingBenchmarkVersion]:
        return self._store.history(agent_name)

    def validate(
        self,
        observations: list[BenchmarkValidationObservation],
        criteria: BenchmarkValidationCriteria | None = None,
    ) -> BenchmarkValidationReport:
        """Compare benchmark scores with an independent future holdout."""

        return LivingBenchmarkValidator().validate(observations, criteria)

    def export_episodes(
        self,
        benchmark: LivingBenchmarkVersion,
        path: str | Path,
        pool_name: str = "heldout",
        result: EvalRunResult | None = None,
    ) -> int:
        """Write channel-style labeled conversation JSONL for one pool."""

        episodes = list(
            benchmark.episodes(self._normalize_pool_name(pool_name))
        )
        if result is not None:
            result_by_id = {
                item.case_id: item for item in result.case_results
            }
            episodes = [
                (
                    episode.with_result(result_by_id[episode.scenario_id])
                    if episode.scenario_id in result_by_id
                    else episode
                )
                for episode in episodes
            ]
        conversations: list[SimTranscript] = [
            episode for episode in episodes
        ]
        return LabeledDataset(
            conversations=conversations,
            metadata={
                "living_benchmark": True,
                "benchmark_id": benchmark.benchmark_id,
                "benchmark_version": benchmark.version,
                "benchmark_pool": pool_name,
            },
        ).write_jsonl(path)

    def _evaluate_episodes(
        self,
        agent: Callable[..., Any],
        episodes: list[BenchmarkEpisode],
        parallelism: int,
        judge_pool: Any,
        pool_name: str,
        benchmark: LivingBenchmarkVersion,
        persist: bool,
    ) -> EvalRunResult:
        cases = [episode.to_eval_case() for episode in episodes]
        result: EvalRunResult = self._sdk.eval.run(
            agent=agent,
            cases=cases,
            parallelism=parallelism,
            judge_pool=judge_pool,
        )
        result.metadata.update(
            {
                "living_benchmark": True,
                "benchmark_id": benchmark.benchmark_id,
                "benchmark_version": benchmark.version,
                "curriculum_level": benchmark.curriculum_level,
                "benchmark_pool": pool_name,
                "labeled_episodes": [
                    episode.with_result(case_result).model_dump(mode="json")
                    for episode, case_result in zip(
                        episodes,
                        result.case_results,
                    )
                    if episode.scenario_id == case_result.case_id
                ],
            }
        )
        if persist:
            self._sdk.data.save_eval_result(result)
            self._sdk.trace.record_eval_run(result, cases=cases)
        return result

    def _persist_benchmark(self, benchmark: LivingBenchmarkVersion) -> None:
        self._store.save(benchmark)
        episode_pools = {
            "heldout": benchmark.eval_episodes,
            "probe": benchmark.probe_episodes,
            "replay": benchmark.replay_episodes,
            "regression": benchmark.regression_episodes,
        }
        for pool_name, episodes in episode_pools.items():
            if not episodes:
                continue
            cases = [episode.to_eval_case() for episode in episodes]
            self._sdk.data.save_eval_cases(
                cases,
                tag=self.eval_tag(benchmark, pool_name),
            )
            self._store.save_episodes(
                benchmark,
                pool_name,
                episodes,
            )

    @staticmethod
    def _normalize_pool_name(pool_name: str) -> BenchmarkSplit:
        aliases = {
            "heldout": BenchmarkSplit.EVAL,
            "eval": BenchmarkSplit.EVAL,
            "probe": BenchmarkSplit.PROBE,
            "replay": BenchmarkSplit.REPLAY,
            "regression": BenchmarkSplit.REGRESSION,
        }
        try:
            return aliases[pool_name]
        except KeyError as exc:
            raise ValueError(f"Unknown benchmark pool: {pool_name}") from exc

    @staticmethod
    def eval_tag(
        benchmark: LivingBenchmarkVersion,
        pool_name: str = "heldout",
    ) -> str:
        return (
            f"living-{benchmark.agent_name}-v{benchmark.version}-"
            f"{pool_name}"
        )
