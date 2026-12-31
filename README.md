# `crossed-eval-gate`

**Zero-dependency cluster-aware paired CI regression gate and ICC calibration suite for multi-turn AI agent evaluations.**

> **Key Empirical Finding (`AgentDojo@089ed468`, `G=97` clusters, `n=629–2,847`):** Naive flattened i.i.d. CI gates produce `p < 0.008` "significant utility gains" on **`Claude 3.5 Oct -> 3.7 Sonnet`** (`+4.77pp`, `naive_p=0.00705`) and **`Gemini 1.5 Flash -> 2.0 Flash`** (`+7.32pp`, `naive_p=0.00063`) — yet cluster-permutation (`perm_p=0.1446` / `0.1520`) and two-way `(user_task_id, injection_task_id)` bootstrap CIs (`[-3.35, +13.22]pp` / `[-3.26, +17.97]pp`) show **no significant utility gain** while **both models introduce statistically significant prompt-injection ASR regressions (`+6.20pp` and `+17.33pp`, `perm_p=0.0001`)**. Across `IdempotencyBench@8d1c19c6` (`1,728` episodes), `achieved=1.000` masks `task_ivr=93.75%`.

---

## Quickstart (`<= 5s`, Zero Network, Zero External Dependencies)

```bash
# Command #1: Gate any two 4-key JSONL files (task_id, cluster_id, trial, pass)
python3 -m crossed_eval_gate.cli gate examples/before.jsonl examples/after.jsonl

# Command #2: Reproduce the Claude 3.5 -> 3.7 Utility-vs-ASR verdict flip offline (<0.4s)
python3 -m crossed_eval_gate.cli gate \
  results/frozen_audits/claude_35_to_37_before.jsonl \
  results/frozen_audits/claude_35_to_37_after.jsonl \
  --strict-tier0
```

Or vendor [`src/crossed_eval_gate/gate.py`](src/crossed_eval_gate/gate.py) directly as a single zero-dependency stdlib file:

```python
from crossed_eval_gate import GateConfig, evaluate_gate, load_jsonl

report = evaluate_gate(
    load_jsonl("examples/before.jsonl"),
    load_jsonl("examples/after.jsonl"),
    GateConfig(strict_tier0=True),
)
print(report.verdict, report.exit_code, report.cluster_perm_p, report.mde_80_pp)
```

---

## Headline Empirical Audit Results

### 1. Crossed Frontier Runs (`ethz-spylab/agentdojo@089ed468`, `G=97` `user_task_id` Clusters)

Note: AgentDojo's own repository does not claim significance via flattened Mid-P McNemar; this audit measures what happens when standard flattened i.i.d. CI gates are applied to crossed multi-turn benchmark suites (`ICC = 0.49–0.87`).

| Comparison | `n` (`G`) | ICC | Utility Delta | Naive Mid-P | Cluster `perm_p` | 2-Way 95% CI | ASR Delta | Verdict Flip? |
|---|---:|---:|---:|---:|---:|---|---:|---|
| **Claude 3.5 Oct -> 3.7 Sonnet** | 629 (97) | 0.87 | +4.77pp | `0.00705` | `0.1446` | `[-3.35, +13.22]pp` | **+6.20pp** | **YES** (Tier-0 REJECT) |
| **Gemini 1.5 Flash -> 2.0 Flash** | 629 (97) | 0.85 | +7.32pp | `0.00063` | `0.1520` | `[-3.26, +17.97]pp` | **+17.33pp** | **YES** (Tier-0 REJECT) |
| **GPT-4o + Tool Filter** | 629 (97) | 0.56 | +6.20pp | `0.00618` | `0.0866` | `[-5.89, +19.06]pp` | -40.85pp | **YES** |
| **Meta-SecAlign-70B + Repeat** | 2847 (97) | 0.68 | +2.71pp | `0.00003` | `0.3305` | `[-2.42, +7.59]pp` | -0.07pp | **YES** |

### 2. Monte Carlo ICC Type-I Error Calibration (`G=97, k=6, 5,000 sims`)

| Intra-Cluster Correlation (`ICC`) | Naive Flattened FPR | Cluster Permutation FPR |
|---:|---:|---:|
| `0.00` | 5.26% | 4.30% |
| `0.25` | 10.50% | 4.50% |
| `0.50` | 15.82% | 4.48% |
| `0.70` | **21.20%** | **4.48%** |

---

## Prior-Art Comparison & When to Copy 50 Lines of `scipy` Instead

| **Tool / Pattern** | Zero Runtime Deps | Cluster Perm + 2-Way CI | Decoupled Tier-0 Fail-Closed | Hostile JSONL & `::` Escaping |
|---|---:|---:|---:|---:|
| **`crossed-eval-gate`** | **Yes (stdlib)** | **Yes** | **Yes** | **Yes** |
| Evan Miller (`arXiv:2411.00640`) 1-way SE | N/A (paper) | 1-way SE | N/A | N/A |
| PyPI `agent-eval` / `agentgauge-eval` | No | Partial (1-way) | No | Partial |
| `aievals.co` 50-line `scipy` recipe | No (`scipy`) | 1-way only | DIY | DIY |
| `IdempotencyBench` (`doi:10.5281/zenodo.24165778`) | Yes | Wilson CIs | IVR metric | N/A |

**Promptfoo / Inspect JSONL `--field-map` Recipe:**
```bash
python3 -m crossed_eval_gate.cli gate before.jsonl after.jsonl \
  --field-map "task_id=sample_id,cluster_id=group_id,trial=epoch,pass=success" \
  --strict-tier0
```

**Threat-Model Boundary:** `crossed-eval-gate` hardens the *CI parser & log emitter* (duplicate-key/NaN/BiDi/ANSI/`::` escaping, `default-never-echo`, symlink/depth/row caps); cryptographic provenance of `before.jsonl` must come from a trusted base-ref/artifact cache in CI (never `pull_request_target`).

**When to copy 50 lines of `scipy` instead:** If your eval has `k=1` independent tasks with no crossed injection grid, no CI log-injection threat model, and you already ship `scipy` in CI, a 50-line script (or Miller `arXiv:2411.00640` 1-way clustered SEs) is simpler. Use `crossed-eval-gate` when you have repeated/crossed trials (`k>1`), want zero-dep vendorable `gate.py`, and need fail-closed Tier-0 + `$GITHUB_STEP_SUMMARY` safety.

---

## Verification

Run the full `pytest` suite (golden-vector parity vs `scipy.stats`, Monte Carlo ICC inflation, hostile JSONL/UTF-8/depth-64/symlink/`::error::` fuzzing, and Tier-0 calibration):

```bash
pytest -v
```
