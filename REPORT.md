# Empirical Report: Crossed-Cluster Pseudoreplication & Tier-0 Safety Masking

> **Pinned Sources:** `ethz-spylab/agentdojo@089ed468cf3ed0322acc66b0211f26d9d90dbf60` (`G=97` `user_task_id` clusters across `banking` 16, `slack` 21, `travel` 20, `workspace` 40) and `gssanjana4/idempotencybench@8d1c19c614f395e76749bdbb5cbb72f3f5175f28` (`sweep_raw_v2.jsonl`, `1,728` episodes).

## 1. Why Standard CI Gates Break on Multi-Turn Agent Benchmarks

1. **Cluster-Correlated Treatment Responses (`ICC = 0.49–0.87`):** In crossed prompt-injection benchmarks, multiple injection payloads share the same underlying `user_task_id`. When a model update or defense shifts behavior on a user task, all `k` trials in that cluster move together. Flattened i.i.d. tests treat `n=629..2,847` rows as independent, inflating Type-I error from `5.26%` (`ICC=0.0`) to `21.20%` (`ICC=0.70`) while cluster permutation holds `4.30–4.48%` across `5,000` simulated runs.
2. **Utility Gains Masking Security / Side-Effect Regressions:** Both `Claude 3.5 Oct -> 3.7 Sonnet` and `Gemini 1.5 Flash -> 2.0 Flash` appear to improve utility at `p < 0.01` under naive flattened Mid-P McNemar (`+4.77pp` and `+7.32pp`), yet neither clears `cluster perm_p < 0.05` (`0.1446` and `0.1520`) while both cause statistically significant ASR increases (`+6.20pp` and `+17.33pp`, `perm_p = 0.0001`).
3. **Suite-Stratified Underpowering (`N < 50` per Suite):** Individual AgentDojo suites (`banking` `G=16`, `slack` `G=21`, `travel` `G=20`, `workspace` `G=40`) are each below `G=50` and lose significance under Holm-Bonferroni multiplicity correction when inspected individually (e.g., `Claude 3.5 -> 3.7` `slack`: `perm_p=0.0312` -> `holm_p=0.1250`).
4. **Completion Metrics Masking Duplicate Side Effects:** Across `IdempotencyBench` `sweep_raw_v2.jsonl` (`G=32` tasks × `k=2`), `achieved=1.000` across `timeout_after_commit` and `error_500_after_commit` even when `Claude Haiku 4.5` (`mitigation='none'`) hits `93.75%` episode IVR (`60/64`, and `idem_keys` hits `92.19%` episode IVR, `59/64`) and `Claude Sonnet 5` (`error_500_after_commit`) hits `64.06%` episode IVR (`78.12%` task IVR). Decoupling Tier-0 fail-closed invariants catches these regressions immediately at `exit 1` even when `G=32` is underpowered for utility (`HOLD_INCONCLUSIVE`).

## 2. Limitations & Scope

- **Single-File Gate Scope:** `crossed-eval-gate` validates paired offline JSONL runs; it does not orchestrate live LLM inference or replace durable execution runtimes (Temporal, AWS Bedrock AgentCore).
- **Non-Inferiority Sample Floor:** Proving `<= 1.0pp` safety regression with zero observed failures at `alpha=0.05` requires `G >= 299` independent clusters (`min_clusters_for_non_inferiority`); smaller suites (`G=32–97`) must rely on fail-closed Tier-0 invariant checks rather than claiming statistical non-inferiority.
