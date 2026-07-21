# EvoForge Experiment Handoff

**Date:** 2026-07-21  
**Repository:** `lhenry15/evoforge`  
**Branch:** `main`  
**Commit:** `78800bfbbfd6c75cd3218b59b6846d477f38da13`  
**Commit message:** `feat(benchmark): add living capability frontier framework`

## Download from the artifact branch

Clone only the handoff branch to avoid downloading the archive during ordinary
development:

```bash
git clone \
  --single-branch \
  --branch experiment-handoff-2026-07-21 \
  git@github.com:lhenry15/evoforge.git
cd evoforge
```

Reconstruct and verify the portable archive:

```bash
cd artifacts/experiment-handoff-2026-07-21
cat evoforge-experiment-transfer-2026-07-21.tar.gz.part-* \
  > evoforge-experiment-transfer-2026-07-21.tar.gz
shasum -a 256 evoforge-experiment-transfer-2026-07-21.tar.gz
```

Expected SHA-256:

```text
717705a7087c8a626ec8befa7ee63215c4e31d91a5222008acbcadc65233587f
```

Extract into a separate workspace:

```bash
mkdir transfer
tar -xzf evoforge-experiment-transfer-2026-07-21.tar.gz -C transfer
```

The archive contains complete Git bundles for EvoForge and τ², the canonical
run directories, the required retail/airline data, and the visualizations.

## 1. Research objective

EvoForge is being developed as a framework for:

1. mining repeated agent failures;
2. representing scenarios in a structured capability space;
3. estimating calibrated failure risk separately from behavioral and epistemic uncertainty;
4. identifying an agent's local success/failure boundary;
5. actively generating and executing controlled probes near that boundary;
6. converting grounded failures into corrective synthetic data; and
7. measuring capability expansion on frozen, untouched support.

The central scientific distinction is:

> Failure risk estimates where the agent is likely wrong. Uncertainty estimates where the behavioral estimate or inferred boundary is unstable or weakly supported.

A stable, consistently wrong scenario can therefore have high failure risk but low uncertainty.

## 2. Implemented framework

### Core benchmark framework

- Versioned living-benchmark schemas and storage.
- Production failure replay, optimization probes, held-out evaluation, and regression pools.
- Family-isolated temporal partitions.
- Contamination checks between optimization and held-out cases.
- Repeated interactive user-agent-tool execution.
- Durable, resumable subprocess-per-unit experiment execution.
- Exact-support analysis that rejects missing, duplicate, failed, timed-out, or unexpected units.

### Capability-frontier estimator

For each scenario node:

- Laplace-smoothed failure risk.
- Pass/fail entropy.
- Semantic-outcome entropy.
- Tool-path entropy.
- Failure-mode entropy.
- Behavioral uncertainty.
- Beta-posterior epistemic uncertainty.
- Decision-threshold proximity.
- Local mutation sensitivity when controlled edges exist.
- Weighted frontier score and acquisition ranking.

### τ² integration

- Native retail and airline tasks.
- Stateful user, agent, environment, and official reward execution.
- Official τ² scoring after episode completion.
- Local Qwen natural-language assertion evaluation.
- Recovery for Qwen textual, schema-shaped, alternate-name, and double-encoded tool calls.
- Invalid model tool calls are recorded as model behavior instead of infrastructure crashes.

## 3. Completed experiments

### 3.1 Exploratory living-benchmark validation

| Run | Living-to-hidden Spearman | Lift over replay | Clustered interval | Interpretation |
|---|---:|---:|---:|---|
| Run 2 | 0.7585 | 0.0272 | [-0.1669, 0.1923] | Criterion not met |
| Run 3 | 0.7314 | 0.0336 | [-0.2527, 0.3163] | Criterion not met |
| Run 4 | 0.7347 | 0.0607 | [-0.2672, 0.4055] | Point thresholds only |
| Run 5 | 0.9305 | 0.1945 | [0.0080, 0.4615] | Exploratory criterion met |

Run 5 compared 14 candidate policies across three targets. Exact replay could be gamed: `replay_patch_all` scored 1.0 on replay but 0.0 on living and hidden cases.

### 3.2 Small remediation validation

- Baseline held-out score: 0.3333.
- Corrected held-out score: 1.0000.
- Improvement: +0.6667.
- Limitation: only six held-out cases; this is a feasibility result, not publication-scale evidence.

### 3.3 Qwen refund capability-frontier run

**Run:** `refund-frontier-qwen35-longrun-v2`  
**Model:** `qwen3.5:9b`  
**Units:** 750/750 succeeded  
**Pilot observations:** 150  
**Future observations:** 600

| Signal | Calibrated AUROC | Average precision | Brier | ECE |
|---|---:|---:|---:|---:|
| Failure risk | 0.7130 | 0.8127 | 0.1775 | 0.0516 |
| Behavioral uncertainty | 0.6054 | 0.7804 | 0.2117 | 0.1538 |
| Frontier score | 0.6395 | 0.8102 | 0.1997 | 0.1142 |

**Conclusion:** empirical failure risk is the strongest current predictor. Behavioral uncertainty and the combined frontier score do not independently support a universal unseen-failure prediction claim.

### 3.4 Qwen τ² retail/airline replication

**Run:** `tau2-frontier-qwen35-longrun-v4b`  
**Protocol:** `tau2-frontier-qwen35-v4`  
**Model:** `qwen3.5:9b`  
**Units:** 320/320 succeeded  
**Infrastructure failures:** 0  
**Timeouts:** 0  
**Task nodes:** 32  
**Pilot rollouts per node:** 3  
**Future rollouts per node:** 7  
**Wall-clock runtime:** approximately 22.6 hours, serial

#### Domain pass rates

| Domain | Calibration pass rate | Future pass rate |
|---|---:|---:|
| Retail | 0.0% | 3.6% |
| Airline | 35.7% | 92.9% |

Retail calibration contains only failures, so a calibrated retail predictor collapses to a constant.

#### Prediction results

##### Airline

| Signal | AUROC | Average precision | Brier | ECE |
|---|---:|---:|---:|---:|
| Failure risk | 0.8365 | 0.3393 | 0.1385 | 0.2909 |
| Behavioral uncertainty | 0.7861 | 0.3393 | 0.3069 | 0.5081 |
| Frontier score | 0.7861 | 0.3393 | 0.3866 | 0.5693 |
| Risk + frontier | 0.7861 | 0.3393 | 0.1381 | 0.2922 |

Adding the frontier score changes airline AUROC by **-0.0505** relative to failure risk.

##### Pooled retail + airline

| Signal | AUROC | Average precision | Brier | ECE |
|---|---:|---:|---:|---:|
| Failure risk | 0.9828 | 0.9786 | 0.1301 | 0.2417 |
| Behavioral uncertainty | 0.8855 | 0.8084 | 0.2980 | 0.4287 |
| Frontier score | 0.8855 | 0.8084 | 0.3378 | 0.3045 |
| Risk + frontier | 0.9794 | 0.9786 | 0.1273 | 0.2417 |

The pooled result is dominated by domain separation: retail is almost always wrong, while airline is almost always correct. It is not evidence of within-domain capability-boundary detection.

## 4. Repeated success and failure patterns

### Airline: three behavioral regimes

| Pilot regime | Nodes | Frontier score | Frozen future success |
|---|---:|---:|---:|
| Stable success, risk 0.2 | 10 | 0.211-0.215 | 68/70 (97.1%) |
| Mixed boundary, risk 0.4 | 1 | 0.468 | 4/7 (57.1%) |
| Stable failure, risk 0.8 | 5 | 0.276-0.286 | 0/35 (0.0%) |

Interpretation:

- Low-risk airline nodes are stable successes.
- High-risk airline nodes are stable failures.
- The highest frontier score belongs to the mixed task, not the stable failures.
- The frontier score behaves like an instability/boundary score, not a monotonic failure score.
- Failure risk therefore ranks future failures better.

Repeated airline success patterns:

- Correct refusal or no-op when policy prohibits the requested action.
- Simple information or verification tasks.
- 32/72 successful future trajectories used no tools.
- 17/72 successful future trajectories used one tool.

Repeated airline failure patterns:

- Multi-operation state changes requiring exact chained updates.
- Flight, passenger, and baggage modifications in one conversation.
- Longer trajectories: 9.82 average agent turns for failures versus 8.36 for successes.
- More tool activity: 1.80 average calls for failures versus 1.31 for successes.
- More recovered malformed textual tool calls: 1.27 versus 0.96.
- Common terminal modes: user ended without success, no tool execution, and maximum agent turns.

### Retail: saturated failure region

| Pilot regime | Nodes | Frontier score | Frozen future success |
|---|---:|---:|---:|
| Mixed pilot, risk 0.4 | 2 | 0.465-0.468 | 2/14 (14.3%) |
| Stable failure, risk 0.8 | 14 | 0.173-0.286 | 0/98 (0.0%) |

Repeated retail failure patterns:

- Identity lookup followed by multi-order or multi-product operations.
- Empty tool path in 41/110 failed future trajectories.
- Repeated `get_user_details` calls using guessed or malformed identifiers.
- Failure to use required lookup tools such as `find_user_id_by_name_zip` or `find_user_id_by_email`.
- Repeated transfer loops.
- Repeated modification calls without satisfying prerequisite state.
- User ended without success: 54 cases.
- No tool execution: 41 cases.
- Maximum agent turns: 15 cases.

Only retail task 24 showed any future success (2/7). It is mainly an information-communication task asking for two shirt materials, with no required database write. The sampled retail support otherwise lies almost entirely beyond Qwen's current capability boundary.

## 5. Current scientific conclusions

### Supported

1. The long-running exact-support infrastructure works on real tool-agent tasks.
2. Pilot failure risk predicts rare future failures in the non-degenerate airline domain.
3. Agent capability is strongly domain-conditional.
4. Repeated trajectories reveal stable-success, mixed-boundary, and stable-failure regimes.
5. The high frontier score on the mixed airline task is consistent with a boundary-instability interpretation.
6. Failure modes and tool paths identify actionable behavioral phenotypes.

### Not supported yet

1. The current uncertainty/frontier score adds predictive value beyond failure risk.
2. The pooled τ² AUROC demonstrates within-domain frontier detection.
3. Native τ² task nodes form a meaningful geometric frontier.
4. Retail supports calibrated boundary estimation under the current task sample.
5. Uncertainty universally predicts unseen failures.
6. Synthetic frontier acquisition expands capability after remediation at publication scale.

## 6. Why the current τ² frontier is incomplete

Native τ² tasks are independent frontier nodes. They are not connected by controlled semantic mutation edges. Consequently:

- `local_instability` is zero for all τ² nodes;
- the frontier score contains entropy, epistemic uncertainty, and threshold proximity, but no measured local gradient;
- unrelated tasks should not be interpreted as adjacent points in a capability space;
- a learned scenario representation and controlled mutations are required for the intended boundary claim.

## 7. Recommended next experiments with a stronger API model

### Experiment A: stronger-model replication on frozen support

Purpose: determine whether retail saturation is specific to Qwen 3.5 9B.

- Preserve the exact 32 task nodes and rollout seeds.
- Run a stronger API agent.
- Use a separate user-simulator model and a separate evaluation model.
- Compare pass rates and task-level regimes without changing the task set.
- Treat this as a new protocol version; never overwrite v4b.

### Experiment B: controlled boundary construction

Purpose: create actual local adjacency.

1. Learn a trajectory/scenario representation.
2. Select stable success, mixed, and stable failure parent tasks.
3. Apply controlled operators:
   - reduce or increase number of requested operations;
   - remove or add identity ambiguity;
   - alter one policy boundary;
   - add one tool/environment failure;
   - increase conversation length;
   - vary exact argument-grounding difficulty.
4. Execute every generated candidate.
5. Connect parent and child with explicit mutation metadata.
6. Estimate local success gradients and uncertainty.

### Experiment C: active acquisition

Compare equal-budget acquisition policies:

- random;
- replay;
- failure paraphrasing;
- failure-risk only;
- uncertainty only;
- risk + boundary uncertainty;
- learned information-gain acquisition.

Primary outcomes:

- novel failures discovered per executed probe;
- boundary-localization error;
- failure recall at fixed budget;
- time to first novel failure;
- calibration and within-domain AUROC/AUPRC.

### Experiment D: remediation and boundary movement

1. Freeze evaluation support before training.
2. Generate corrective SFT or preference examples only from acquired, executed failures.
3. Train or prompt-remediate the agent.
4. Re-run exactly equal rollout counts per frozen node.
5. Measure probability-weighted success mass gained minus regressions.
6. Use family-clustered intervals.

## 8. API migration blockers in the current runner

`examples/tau2_frontier_longrun.py` accepts a LiteLLM model name, but the frozen protocol remains Ollama-specific:

1. `ollama_model_digest()` is called during protocol construction.
2. Each unit verifies the local Ollama model digest.
3. `ollama_base_url` is used as `api_base`.
4. `think=False` is sent to agent, user, and evaluator calls.
5. Agent, user simulator, and evaluator share one model.
6. Provider API-key environment variables are not explicitly included in the unit manifest allow-list.
7. Cost, rate-limit, provider request ID, and provider model-revision metadata are not recorded.

Do not point v4b at a remote endpoint. Create a new provider-neutral protocol version.

## 9. Required provider-neutral refactor

Recommended new protocol fields:

- `agent_litellm_model`
- `user_litellm_model`
- `evaluation_litellm_model`
- `api_base` as optional
- `provider`
- `model_identity` or externally supplied immutable model/version fingerprint
- separate JSON argument dictionaries for agent, user, and evaluator
- provider credential environment-key allow-list
- request concurrency and rate limits
- token and cost accounting
- provider request IDs

Provider-specific arguments such as `think=False` must be optional rather than universal.

Suggested new protocol version:

```text
tau2-frontier-api-v1
```

## 10. Reproduction environment

- Python: 3.12
- τ² version: 1.0.1
- τ² source commit: `cf71a8070269883e38a365ffa85f78f46844c1f4`
- LiteLLM: 1.82.6
- Pydantic: 2.13.4
- NumPy: 2.5.1
- scikit-learn: 1.9.0
- HTTPX: 0.28.1
- OpenAI Python package: 2.46.0

Current local model:

- Ollama model: `qwen3.5:9b`
- LiteLLM model: `ollama/qwen3.5:9b`
- Model digest: `6488c96fa5faab64bb65cbd30d4289e20e6130ef535a93ef9a49f42eda893ea7`
- Temperature: 0.7
- Maximum agent turns: 15
- Maximum generation tokens: 1024
- Qwen thinking disabled

## 11. Important artifacts

### Repository

```text
/Users/kl87/evoforge
```

### Canonical τ² run

```text
/Users/kl87/.copilot/session-state/2ae57495-aab2-4131-bd09-2688e6063cb4/files/tau2-frontier-qwen35-longrun-v4b
```

Important files:

- `analysis.json`
- `protocol/tau2-frontier-protocol.json`
- `protocol/requested-manifest.json`
- `run/heartbeat.json`
- `run/units/`
- `run/logs/`

### Canonical refund run

```text
/Users/kl87/.copilot/session-state/2ae57495-aab2-4131-bd09-2688e6063cb4/files/refund-frontier-qwen35-longrun-v2
```

### τ² source

```text
/Users/kl87/.copilot/session-state/2ae57495-aab2-4131-bd09-2688e6063cb4/files/tau2-bench
```

### Result visualizations

```text
/Users/kl87/.copilot/session-state/2ae57495-aab2-4131-bd09-2688e6063cb4/files/tau2-frontier-findings-dashboard.html
/Users/kl87/.copilot/session-state/2ae57495-aab2-4131-bd09-2688e6063cb4/files/evoforge-neurips-algorithm-figure.html
```

## 12. Transfer checklist

1. Restore EvoForge from GitHub or `evoforge-main.bundle`.
2. Restore τ² from its source bundle at commit `cf71a807...`.
3. Copy the retail and airline τ² domain data.
4. Copy the canonical refund and τ² result directories.
5. Create a Python 3.12 environment.
6. Install EvoForge and τ² dependencies.
7. Implement and test the provider-neutral protocol changes.
8. Configure API credentials only through environment variables or a secret manager.
9. Run one retail and one airline smoke unit.
10. Freeze a new protocol and requested manifest.
11. Run the stronger-model frozen-support replication.
12. Analyze each domain separately before pooled reporting.

## 13. Bottom line

The project should continue, but the next contribution is not another larger run of the same entropy score.

The evidence now motivates a sharper method:

> Learn a scenario space, identify stable-success, mixed-boundary, and stable-failure regions through repeated execution, actively query controlled local mutations, and claim expansion only when remediation moves success probability on frozen support.
