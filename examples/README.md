# Multi-party simulator & synthesis examples

EvoForge can ingest **labeled, multi-party, multi-turn conversations** through a
generic `ConversationSimulator` seam (`evoforge.eval.simulator`). A simulator
consumes a generic `SimScenario` and returns a `SimTranscript` whose turns and/or
whole conversation may carry **labels** (presence flags, verdicts, rubric scores,
…). EvoForge then turns transcripts into `EvalCase` objects for scoring or mines
them for training data — staying decoupled from *how* any particular simulator
works.

It also ships a **native, scenario-driven synthesis** backbone (no extra deps):
a `Seed` (the control surface) → `ConversationGenerator` (single- or multi-party)
→ an open, self-certified labeler set. `examples/live_synthesis.py` exercises that
whole backbone against a real LLM.

## Files

| File | Deps | What it shows |
| --- | --- | --- |
| [`multiparty_simulator.py`](multiparty_simulator.py) | none | Offline, runnable demo of the seam using the built-in `ScriptedSimulator`: build `SimScenario`s, produce labeled `SimTranscript`s, convert to `EvalCase`s. Instant (no LLM in the loop). |
| [`live_synthesis.py`](live_synthesis.py) | a chat endpoint + `requests` | **Live** end-to-end demo of the `ScenarioSynthesizer` pipeline over a real LLM. Two cases: **(A) group `channel.md`** — members state standing preferences/todos, the agent records them into `channel.md` and applies them (multi-party); **(B) skill fail→fix→works** — the agent's first attempt fails, it authors/fixes a skill, the retry succeeds (single user). Writes a labeled JSONL per case. |
| [`living_benchmark_validation.py`](living_benchmark_validation.py) | Ollama with `qwen3:8b` generator + `qwen3.5:9b` agent | Controlled chronological study: expand real failed conversations into probe/eval siblings, convert only failed probes into oracle-validated SFT/DPO records, compare exact replays vs curriculum expansion on independently authored hidden cases, and measure criterion validity. |
| [`interactive_refund_validation.py`](interactive_refund_validation.py) | Ollama with `qwen3:8b` generator + `qwen3.5:9b` agent | Run 6: execute generated refund episodes through the benchmark-neutral user-agent-tool runner, retain actual trajectories for correction, and compare baseline vs corrected held-out performance. |
| [`capability_frontier_validation.py`](capability_frontier_validation.py) | none | Controlled mechanism study over refund, flight, and code-review scenario graphs: calibrate frontier uncertainty, compare acquisition baselines, and measure distribution-weighted expansion after local remediation. |
| [`refund_frontier_longrun.py`](refund_frontier_longrun.py) | Ollama with `qwen3.5:9b` | Frozen resumable confirmatory protocol: 30 controlled refund nodes, five pilot and 20 sealed rollouts per node, source/model integrity checks, exact-support analysis, and subprocess isolation. |
| [`tau2_temporal_manifest.py`](tau2_temporal_manifest.py) | Python 3.12 + `evoforge[tau2]` | Load an official tau2 domain and freeze target-workflow families into development, future, reserve, and decoy windows. |

## Run the offline demo

```bash
python examples/multiparty_simulator.py
```

## Run the live synthesis demo (real LLM)

```bash
# Prereqs: an OpenAI-compatible /v1/chat/completions endpoint; requests installed.
$env:PROXY_BASE_URL="http://127.0.0.1:8787"; $env:PROXY_MODEL="gpt-5.2-chat"
python examples/live_synthesis.py
```

## Run the living-benchmark validity study

```bash
ollama pull qwen3:8b
ollama pull qwen3.5:9b
python examples/living_benchmark_validation.py \
  --ollama-base-url http://localhost:11434 \
  --output tmp/living-benchmark-validation.json
```

Alongside the report JSON, the study writes channel-style labeled conversation
datasets for `replay`, `probe-before-correction`, `evaluated-probe`,
`remaining-probe`, `heldout-eval`, and `regression`. Each JSONL line is a complete
`SimTranscript` with turns, per-turn labels, conversation labels, expected target,
simulator, pool metadata, and parent episode IDs.

The study deliberately distinguishes a controlled **criterion-validity** result from
temporal prediction on future customer traffic. It includes brittle exact-replay
patches, partial policy fixes, a deterministic case/response oracle, failed-probe
SFT/DPO conversion, and bootstrap uncertainty. A completed run may exit `2` when
its precommitted proof criteria are not met; the JSON artifact is still the result
and must not be discarded or retuned post hoc.

## Run the interactive episode study

```bash
python examples/interactive_refund_validation.py \
  --ollama-base-url http://localhost:11434 \
  --output tmp/interactive-refund-validation.json
```

Run 6 writes evaluated-probe, regression, baseline-heldout, and
corrected-heldout JSONL datasets. Synthetic generation supplies user-side
scenario details only; evaluated assistant and tool turns come from the real
candidate agent and environment.

## Freeze the tau2 pseudo-temporal study

```bash
python examples/tau2_temporal_manifest.py \
  --domain retail \
  --source-revision cf71a8070269883e38a365ffa85f78f46844c1f4 \
  --output tmp/tau2-retail-temporal-manifest.json \
  --plans-output tmp/tau2-retail-development-plans.jsonl \
  --sealed-state /secure/tau2-retail-sealed-state.json
```

The manifest records native historical/calibration task IDs and official split
membership, but partitions complete task families. Historical failures may
parent EvoForge descendants; calibration may set thresholds; future remains
unopened until the benchmark and correction policy are frozen. Future IDs are
opaque commitments and future task contents are omitted from the plans JSONL
unless `--reveal-future` is explicitly supplied. A sealed reserve prevents the
future set from being inferred as the complement of development IDs; a sealed
decoy prevents reserve membership from being inferred after reveal. Keep the
private frozen mapping, corpus digest, seed, and key outside the development
workspace. Reveal rejects corpus drift, and reserve/decoy stay hidden.

## Run the controlled capability-frontier study

```bash
python examples/capability_frontier_validation.py \
  --benchmark all \
  --output tmp/capability-frontier-validation.json
```

This offline study validates the frontier mechanics on explicit structured risk
landscapes. It is not an external-benchmark claim; use the tau2 integration for
confirmatory agent experiments after policies and thresholds are frozen.

## Run the resumable Qwen refund frontier

```bash
python examples/refund_frontier_longrun.py build \
  --output-dir tmp/refund-frontier-qwen

python examples/refund_frontier_longrun.py run \
  --output-dir tmp/refund-frontier-qwen \
  --max-workers 1

python examples/refund_frontier_longrun.py analyze \
  --output-dir tmp/refund-frontier-qwen
```

The default manifest contains 750 independently retryable units. The model
digest, rollout/scoring source digest, scenario corpus, seeds, sampling
temperature, and exact pilot/future support are frozen before execution.

It is a thin wiring script over the reusable pipeline: it (1) authors the
**seeds** (the situation + participants), (2) authors + self-certifies the
**labelers** (what to measure), then calls `ScenarioSynthesizer.build_dataset(...)`
to generate and honestly label each conversation, writing
`datasets/channel_md_sample.jsonl` and `datasets/skill_fix_sample.jsonl`. **To
produce your own dataset, change only the seeds and the labelers** — the same
surface the evolution loop drives. Labels use an n-of-m **vote ensemble** with a
verbatim guard.

## Plugging in your own simulator

The seam is feature-agnostic: implement `ConversationSimulator` (a
`simulate(scenario)` method returning a `SimTranscript`) and inject it into
`evoforge.eval`'s `run_simulated`, or drive it directly:

```python
from evoforge.eval.simulator import SimScenario, simulate_many
from evoforge.eval.connectors import NativeMultiPartySimulator

sim = NativeMultiPartySimulator(pool=my_pool)        # generate + label, no extra deps
transcripts = simulate_many(sim, scenarios)
for t in transcripts:
    print(t.model_dump_json())
```

## Sample transcript shape

A turn's `labels` map carries the per-turn annotation, for example a certified
presence label:

```jsonc
{
  "party_id": "alice", "role": "user", "is_agent": false,
  "content": "Going forward, keep the summary as a bulleted list.",
  "labels": {
    "target_presence": {
      "present": true, "verbatim_only": false, "votes": "3/3",
      "fields": { "expresses_target": {"value": true, "evidence": "..."} }
    }
  }
}
```
