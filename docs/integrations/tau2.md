# Tau2 Adapter

Tau2 is an optional external benchmark, not an EvoForge data model. Its adapter
lives entirely under `evoforge.integrations.tau2` and imports tau2 lazily.
EvoForge core therefore remains importable on Python 3.10, while native tau2
execution runs in a separate Python 3.12+ environment.

```bash
pip install "evoforge[tau2]"
```

## Boundary mapping

| Tau2 surface | EvoForge seam |
| --- | --- |
| `Task` | `ScenarioPlan` |
| half-duplex user simulator | `EpisodeActor` |
| assistant and user tools | `EpisodeEnvironment` |
| official reward evaluator | `OutcomeOracle` |
| native message trajectory | canonical `SimTranscript` |

The adapter preserves native task IDs, official split membership, user versus
assistant tool requestors, database hashes, and reward details. Tau2 objects are
stored only as JSON-compatible metadata; no native class appears in canonical
episode schemas.

```python
from evoforge.eval.interactive import InteractiveEpisodeRunner
from evoforge.integrations.tau2 import build_tau2_episode, load_tau2_tasks

task = load_tau2_tasks("retail", official_split="train")[0]
episode = build_tau2_episode(
    task,
    domain="retail",
    user_llm="openai/gpt-4.1-mini",
    official_split="train",
)

result = InteractiveEpisodeRunner().run(
    agent=my_agent,
    plan=episode.plan,
    actor=episode.actor,
    environment=episode.environment,
    oracle=episode.oracle,
)
```

`episode.assistant_tools` and `episode.domain_policy` are available when the
candidate agent wrapper needs native tool schemas or policy context.

## Pseudo-temporal protocol

The study never randomly splits task instances:

1. Derive a workflow family from stable policy and target workflow semantics,
   excluding incidental lookup/read steps and task-specific assertions.
2. Assign each complete family to historical, calibration, future, sealed
   reserve, or sealed decoy pools that mask blind membership.
3. Discover failures and generate descendants from historical only.
4. Use calibration only for precommitted thresholds and qualification.
5. Freeze the EvoForge benchmark, correction policy, and candidate set.
6. Reveal future and report native tau2 pass rate, future-failure recall,
   rank correlation, calibration error, and lift over exact replay.

Official tau2 train/test membership is retained on every assignment for analysis.
If one workflow family crosses the official split, the family still remains in
one pseudo-temporal window to prevent template leakage.

```bash
python examples/tau2_temporal_manifest.py \
  --domain retail \
  --source-revision cf71a8070269883e38a365ffa85f78f46844c1f4 \
  --sealed-state /secure/tau2-retail-sealed-state.json
```

By default, the plans JSONL contains historical and calibration tasks only, and
future/reserve/decoy task IDs, families, and split metadata are replaced by keyed
commitments in the public manifest. The private sealed-state file contains the
frozen assignment, corpus digest, partition seed, and commitment key and must
stay outside the development workspace.

After the benchmark and candidate set are frozen:

```bash
python examples/tau2_temporal_manifest.py \
  --domain retail \
  --reveal-future \
  --sealed-state /secure/tau2-retail-sealed-state.json \
  --output tmp/tau2-retail-revealed-manifest.json \
  --plans-output tmp/tau2-retail-revealed-plans.jsonl
```

Reveal opens the frozen mapping rather than recomputing it and rejects a changed
task corpus or split configuration. Reserve and decoy remain sealed after future
is revealed.
