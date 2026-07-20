# Foundry Architecture

## North Star

> An agent that continuously improves itself from data — with zero human intervention —
> while maintaining trustworthy, never-stale evaluation standards.

The "data-centric" framing means: **data is the source of truth for every improvement
decision.** You don't manually tweak prompts or decide when to retrain. The data tells
you what's broken, what to fix, and when to promote.

---

## Design Principles

1. Zero-to-running in 3 lines for simple cases
2. Decorator-first instrumentation — no rewriting agent code
3. Sensible defaults everywhere — override only what you need
4. All subsystems composable independently
5. Explicit > magic for anything that touches data or models

---

## Six-Layer Stack

```
┌─────────────────────────────────────────────────────────────────┐
│  AGENT RUNTIME / ENVIRONMENT                                    │
│  (LangGraph, AutoGen, EvoAgentX, Custom...)                     │
└────────────────────────┬────────────────────────────────────────┘
                         │ @instrument hooks
                         ▼
┌─────────────────────────────────────────────────────────────────┐
│  LAYER 1: TELEMETRY & COLLECTION                                │
│  trajectory logger · user feedback · cost + latency metadata    │
└────────────────────────┬────────────────────────────────────────┘
                         ▼
┌─────────────────────────────────────────────────────────────────┐
│  LAYER 2: DATA STORE & VERSIONING                               │
│  EvalRegistry · TrainRegistry · SkillRegistry                   │
│  GroupContextRegistry · PerUserContextStore                     │
│  git-like versioning · quality metadata · dedup indexes         │
└────────────────────────┬────────────────────────────────────────┘
                         ▼
┌─────────────────────────────────────────────────────────────────┐
│  LAYER 3: DATA FACTORY                                          │
│  Generator (multi-LLM) → Labeler → UQ → Quality Gate           │
│  Modes: scratch · mutation · trajectory mining · self-play ·    │
│         distillation                                            │
│  Formats: SFT · DPO · PRM · tool traces                        │
└────────────────────────┬────────────────────────────────────────┘
                         ▼
┌─────────────────────────────────────────────────────────────────┐
│  LAYER 4: EVOLUTION ENGINE                                      │
│  SaturationDetector · FailureDetector · DriftDetector           │
│  EvalEvolver · TrainEvolver · SkillEvolver                      │
│  FineTuneTrigger · A/B Test · Promotion                         │
└────────────────────────┬────────────────────────────────────────┘
                         ▼
┌─────────────────────────────────────────────────────────────────┐
│  LAYER 5: FINE-TUNE ORCHESTRATION                               │
│  LoRABackend · OpenAIFineTuneBackend · (extensible)             │
│  Training job launcher · model version manager                  │
└────────────────────────┬────────────────────────────────────────┘
                         ▼
┌─────────────────────────────────────────────────────────────────┐
│  LAYER 6: OBSERVABILITY & GOVERNANCE  (V1.0)                    │
│  provenance dashboard · evolution audit log · PII filter        │
│  human review queue · privacy assertions                        │
└─────────────────────────────────────────────────────────────────┘
```

---

## The Evolution Flywheel

```
Agent runs → trajectories collected → data curated
    ↑                                      ↓
Model promoted ← fine-tune triggered ← eval detects gaps
    ↑                                      ↓
A/B test passes ← skill registry updated ← targeted data generated
```

### Eval ↔ Train Co-Evolution (Key Innovation)

```
EVAL → TRAIN:  capability score < 0.6  → FailureDetector fires
               → targeted training data generated for that capability
               → fine-tune → score rises → then eval can expand

TRAIN → EVAL:  capability score > 0.85 → SaturationDetector fires
               → harder eval cases generated for that capability
               → benchmark stays discriminating as model improves
```

### Evolution Cycle Phases

```
Phase 1: OBSERVE    drift check · run eval · per-capability breakdown
Phase 2: DECIDE     classify: failing | healthy | saturating
Phase 3: EVOLVE     targeted data gen · eval expansion · fine-tune
Phase 4: REPORT     what changed · why · confidence · next cycle ETA
```

### Living Benchmark Curriculum

Production failures are never treated as a one-time test result. EvoForge groups
them into stable failure modes and advances each mode through a versioned
curriculum:

```
real failed labeled conversation
    ├── replay: exact known incident + observed failed agent turn
    ├── probe branch: optimization descendants eligible for correction
    │       └── regression: exposed failed probe + accepted correction label
    └── eval branch: unseen descendants used only as held-out evidence
```

Probe and eval siblings advance through new wording, constraints, multi-turn
behavior, tool failures, adversarial pressure, and boundary conditions. The real
failed response remains labeled on its parent episode so the synthesis engine can
preserve the root cause, while child generation is instructed to change surface
details rather than copy the incident. Training data is never generated
independently: only a real failed probe can be converted into SFT or DPO using its
exact conversation prefix and failed response.

Every pool is stored canonically as a labeled `SimTranscript`, compatible with the
JSONL emitted by `ScenarioSynthesizer`. `EvalCase` is now a derived runtime view:
the hidden synthetic reference or observed failed response stays in the episode,
while only the configured conversation prefix is sent to the agent. Execution
appends the real agent turn and attaches deterministic score/pass/fail labels.

Curriculum lineage is recursive and split-safe. Level 1 probe/eval siblings descend
from the real replay episode. Later held-out levels descend from prior held-out
episodes, while later optimization levels descend from probes or corrected
regressions. This allows the synthesis engine to make a concrete failed
conversation progressively harder without crossing evidence pools.

```python
version = sdk.benchmark.update("my_agent", pool=pool)
probe_result = sdk.benchmark.evaluate_probes(my_agent, version)
version = sdk.benchmark.derive_training(
    version,
    probe_result,
    pool=pool,
    response_validator=validate_response,
    correction_provider=canonical_correction,
)
result = sdk.benchmark.evaluate(my_agent, version, judge_pool=pool)
sdk.benchmark.export_episodes(
    version,
    "regressions.jsonl",
    pool_name="regression",
)
```

Each persisted version is an immutable snapshot containing its source traces,
failure signatures, four evidence pools, accepted failed-episode corrections,
parent version, and contamination report. Exposed probes move to regression
coverage and never remain in the held-out pool.

### Interactive Episode Execution

Interactive execution is benchmark-neutral and depends on five small seams:

```
ScenarioPlan
    + EpisodeActor
    + EpisodeEnvironment
    + real agent
    + OutcomeOracle
        ↓
InteractiveEpisodeRunner
        ↓
canonical SimTranscript
```

The actor generates user-side behavior and may call user-controlled tools. The
real agent is invoked on every assistant turn. Agent tool calls execute against
the environment, and their results are returned immediately to the agent
without requiring an artificial user turn. The oracle evaluates the observable
trajectory and world state and decides when the episode is terminal.

Executed transcripts replace the generated prefix when a result is attached to
a `BenchmarkEpisode`. Consequently, failed-probe correction sees the exact
conversation and tool history before the final failed response. Static
`EvalCase` evaluation remains available as a compatibility path.

External suites are adapters over these seams. The optional
`evoforge.integrations.tau2` package maps native tasks, users, tools, and rewards
into `ScenarioPlan`, `EpisodeActor`, `EpisodeEnvironment`, and `OutcomeOracle`.
It is dynamically imported because tau2 requires Python 3.12 while EvoForge core
supports Python 3.10. Removing the integration package leaves canonical schemas,
benchmark generation, and interactive execution unchanged.

Tau2 user-controlled tools preserve native dual-control behavior: their results
return to the user simulator before the agent is invoked. Assistant tool results
still return immediately to the agent. Requestor attribution is carried by the
generic `ToolCall` model rather than a benchmark-specific type.

Pseudo-temporal validation is family-isolated. EvoForge derives a stable family
from policy text and target workflow semantics while excluding incidental lookup
steps and task-specific assertions, then assigns complete families to historical,
calibration, future, sealed reserve, or sealed decoy pools. Reserve and decoy
together prevent future or reserve membership from being recovered by
subtraction. Official tau2 split membership remains attached as provenance, but
never overrides the no-family-overlap rule. Blind task IDs and family metadata
are keyed commitments until the explicit reveal step.

### Capability Frontier

`CapabilityFrontier` turns a benchmark pool into a graph where nodes are
executable episodes and edges are controlled curriculum or lineage mutations.
Repeated rollouts estimate three distinct signals:

- failure risk: posterior probability that the scenario fails
- behavioral uncertainty: disagreement in outcomes, semantic actions, tool paths,
  and failure modes
- epistemic uncertainty: uncertainty caused by limited rollout support

Local sensitivity is measured only across matched `source_key` mutations and is
shrunk when either endpoint has little rollout support. Frontier acquisition can
then combine calibrated failure risk, frontier uncertainty, severity, missing
coverage, and execution cost without treating uncertainty as equivalent to risk.

```python
graph = sdk.benchmark.frontier(version, pool_name="heldout")
analysis = sdk.benchmark.analyze_frontier(
    version,
    repeated_eval_runs,
    pool_name="heldout",
)
ranked = graph.rank_acquisitions(analysis)
```

Expansion compares the same weighted target nodes before and after remediation,
requires equal rollout support, and reports success-mass gain, fixed scenarios,
regressions, and uncertainty reduction. The controlled refund, flight, and
code-review study is a mechanism check with known synthetic risk landscapes; it
does not replace confirmatory execution on real agents or external benchmarks.

### Resumable Confirmatory Execution

Long experiments are split into independent subprocess units rather than one
monolithic job. `ExperimentManifest` freezes unit order, commands, timeouts,
retry budgets, resolved executables, the effective-environment fingerprint, and
the runner configuration/source digest. A changed protocol or execution
environment cannot silently resume into an existing output directory.

```python
from evoforge.benchmark import ExperimentManifest, ExperimentUnit

manifest = ExperimentManifest(
    experiment_id="refund-qwen-confirmatory-v1",
    units=[
        ExperimentUnit(
            unit_id="scenario-017-seed-04",
            argv=["python", "run_refund_case.py", "--scenario", "17", "--seed", "4"],
            timeout_seconds=900,
            max_retries=1,
        )
    ],
)
summary = sdk.benchmark.run_resumable(
    manifest,
    output_dir="runs/refund-qwen-confirmatory-v1",
    max_workers=4,
)
```

Each JSON-producing unit must write exactly one JSON document to stdout. Stdout
and stderr are streamed to capped per-attempt logs; oversized, malformed, or
non-UTF-8 output becomes an explicit failed attempt. Atomic unit results include
attempt history and log hashes, and are integrity-checked before reuse.
`results.jsonl` is rebuilt deterministically from verified unit artifacts.

The runner uses a kernel advisory lock, durable in-progress journals, a launch
handshake, process-session cleanup, bounded timeouts, and periodic heartbeats.
After a runner crash, a recorded live process group is terminated and the
attempt is marked interrupted before retry. Commands receive
`EVOFORGE_EXPERIMENT_ID`, `EVOFORGE_MANIFEST_DIGEST`, `EVOFORGE_UNIT_ID`,
`EVOFORGE_ATTEMPT`, and `EVOFORGE_ATTEMPT_ID` for audit and idempotency.
Explicitly detached descendants that escape the process session but retain
output pipes cause the attempt to fail instead of hanging the run.

### Living Benchmark Validation

`sdk.benchmark.validate(...)` compares benchmark scores with an independently
scored holdout. It reports:

- rank correlation and candidate-grouped bootstrap intervals
- replay-only correlation and paired correlation lift
- binary agreement and Cohen's kappa
- hidden-failure recall
- mean absolute error

Lift is computed only over observations that have both living-benchmark and replay
scores, so both correlations use the same population.

Generated eval cases pass three independent critical gates before entering a
snapshot:

1. the case exercises the source root cause
2. all task and system-policy prerequisites are present
3. the requested curriculum variation is actually satisfied

Grounding and quality verdicts fail closed when a judge does not return verifiable
output. High-stakes cases can supply executable case validators, response
validators, and canonical correction providers instead of trusting semantic
judgment alone.

In the controlled Run 5 Qwen study, the unified benchmark passed all
precommitted criterion-validity thresholds with complete target coverage: rank
correlation `0.9305`, failure recall `0.9167`, and correlation lift over replay
`0.1945`. Five oracle-valid corrections derived from failed probes raised hidden
few-shot performance from `0%` to `100%`. This is still not a temporal customer
study, so the result does not establish prediction on future production traffic.

---

## Data Artifacts

### EvalLabel Schema (5 Components)
```
gold_answer           Optional[str]      reference answer (or None)
valid_answer_variants List[str]          semantically equivalent answers
scoring_rubric        RubricSpec         dimensions + weights + scale
scoring_function      Optional[Callable] auto-synthesized executable scorer
metadata              dict               difficulty · tags · confidence ·
                                         provenance · is_reference_free
```

### Eval Case Taxonomy
```
SingleTurnEvalCase     single user · single exchange
MultiTurnEvalCase      single user · multi-turn · UserSimulator
                       3-layer scoring: task + milestones + step quality
MultiPartyEvalCase     multi-user · GroupContext · MultiPartySimulator
                       conflict scenarios · privacy assertions ·
                       individual satisfaction targets (min not avg)
```

### Training Data Formats
```
SFT          (instruction, response)
DPO          (instruction, chosen, rejected)   current vs. teacher model
             margin filter: gap must be >= threshold
PRM          (trajectory, [step_scores])        turn-level process supervision
             one score per agent turn (user_reply OR tool_call = 1 turn)
ToolTraces   (instruction, tool_calls[], results[], final_response)
```

### Label Confidence Grades
```
Grade A  ★★★★★  executable verify / env feedback   → auto-approve eval + train
Grade B  ★★★★☆  multi-model ensemble consensus     → auto-approve train only
Grade C  ★★★☆☆  single model / low confidence      → HITL queue
```

---

## Task Type Routing

| Task Type | Label Strategy | Default Formats | Bootstrap Mode |
|---|---|---|---|
| Code / SQL | Execute + verify | SFT + DPO | Generate → run tests |
| Math / Reasoning | Symbolic checker | SFT + PRM | Generate → verify |
| Tool Use / API | Environment feedback | SFT + Tool Traces | Sandbox rollout |
| RAG / Knowledge | Retrieval + ensemble | SFT + DPO | Generate Q + verify |
| Planning / Multi-step | LLM judge consensus | SFT + PRM | Self-play |
| Conversation | Judge + reward model | DPO-heavy | Persona injection |

Composite types: use highest-trust strategy available.

---

## Multi-Party Architecture

```
Agent context stack per response:
  PerUserContext[user_A]   PRIVATE — never surfaces to other users
  PerUserContext[user_B]   personal prefs · private history · auth
  PerUserContext[user_C]

  GroupContext             SHARED — informs all responses
                           decisions · DRIs · norms · conflicts
                           active initiatives · communication prefs

  ConversationHistory      EPHEMERAL — bounded window
  EnvironmentState         LIVE — current world state
  ToolManifest             STATIC — available actions
```

### GroupContext Bootstrap Paths
```
Zero-shot:    task_spec + member roles → multi-LLM synthesizes GroupContext
Chat log:     Slack/Discord/Teams export → extract decisions · DRIs ·
              conflicts · norms via behavioral pattern mining + UQ
Merge:        chat log takes priority · zero-shot fills gaps
```

---

## Environment Layer

```
Mode 1: Built-in SyntheticEnv (zero config)
  Input:  tool manifest (signatures + descriptions)
  Auto-generates: entity model · response simulator · world state tracker
                  failure injector · goal state verifier

Mode 2: External Sandbox (pluggable via EnvironmentProtocol)
  DockerSandboxConnector · HTTPSandboxConnector · MCPConnector
  WebArenaConnector · OSWorldConnector · custom

Fidelity ladder:
  Stage 1: SyntheticEnv (bootstrap)
  Stage 2: SyntheticEnv + real response examples (grounded)
  Stage 3: Staging API (real responses, no prod risk)
  Stage 4: Production mirror (highest fidelity)
```

---

## Uncertainty Quantification

```
Tier 4: Executable verification      → confidence = 1.0, skip UQ
Tier 1: Semantic entropy             → cluster outputs, compute H
         (Farquhar et al. NeurIPS 2024)
Tier 2: Multi-model ensemble         → agreement score = 1 - σ/range
Tier 3: Conformal prediction wrapper → statistically valid intervals
         (eval data only — strict guarantees required)
```

---

## Technology Decisions

| Decision | Choice | Rationale |
|---|---|---|
| Storage default | Local filesystem + SQLite metadata | Zero config, pluggable to S3/GCS |
| Fine-tune backends | LoRA (HuggingFace PEFT) + OpenAI API | Local GPU + cloud both supported |
| Multi-LLM router | Copilot SDK (default) + LLMPool protocol | Multi-model bootstrap + swappable |
| License | Apache 2.0 | Enterprise-friendly + patent protection |
