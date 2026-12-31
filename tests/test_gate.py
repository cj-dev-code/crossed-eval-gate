"""Comprehensive pytest suite for crossed-eval-gate (scipy parity + hostile CI fuzzing)."""
from __future__ import annotations

import json
import math
import pathlib
import sys

import pytest
from scipy import stats

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from crossed_eval_gate.calibration import simulate_crossed_null
from crossed_eval_gate.cli import main as cli_main
from crossed_eval_gate.gate import (
    EvalRow,
    GateConfig,
    SchemaError,
    bh_fdr,
    clopper_pearson_upper,
    compute_icc,
    escape_ci_text,
    evaluate_gate,
    exact_mid_p_mcnemar,
    holm_bonferroni,
    load_jsonl,
    min_clusters_for_non_inferiority,
    paired_cluster_permutation_p,
    parse_field_map,
    two_way_cluster_ci,
)


def _write_jsonl(path: pathlib.Path, rows: list[dict]) -> pathlib.Path:
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return path


def test_scipy_golden_parity_midp_clopper_pearson_fdr():
    for b, c in [(15, 5), (8, 2), (5, 0), (10, 10), (0, 0)]:
        ours = exact_mid_p_mcnemar(b, c)
        n = b + c
        if n == 0 or b == c:
            assert ours == 1.0
        else:
            k = min(b, c)
            # scipy binomtest(k-1) + 0.5*pmf(k)
            p_lt = stats.binom.cdf(k - 1, n, 0.5)
            p_eq = stats.binom.pmf(k, n, 0.5)
            expected = min(1.0, 2.0 * (p_lt + 0.5 * p_eq))
            assert math.isclose(ours, expected, rel_tol=1e-9, abs_tol=1e-12)

    # Clopper-Pearson 95% one-sided upper bound parity
    for k, n in [(0, 299), (1, 100), (3, 97)]:
        ours_cp = clopper_pearson_upper(k, n, alpha=0.05)
        expected_cp = stats.beta.ppf(0.95, k + 1, n - k)
        assert math.isclose(ours_cp, expected_cp, rel_tol=1e-6, abs_tol=1e-6)

    assert min_clusters_for_non_inferiority(1.0, 0.05) == 299

    ps = [0.006, 0.04, 0.21, 0.001]
    assert [round(x, 6) for x in bh_fdr(ps)] == [round(x, 6) for x in stats.false_discovery_control(ps, method="bh")]
    assert [round(x, 6) for x in holm_bonferroni(ps)] == [0.018, 0.08, 0.21, 0.004]


def test_icc_computation_and_mc_inflation():
    low_icc = {f"c{i}": [1.0, 0.0, 1.0, 0.0] for i in range(20)}
    high_icc = {f"c{i}": [1.0, 1.0, 1.0, 1.0] if i % 2 == 0 else [0.0, 0.0, 0.0, 0.0] for i in range(20)}
    assert compute_icc(low_icc) == 0.0
    assert compute_icc(high_icc) > 0.95

    res = simulate_crossed_null(n_clusters=80, k_per_cluster=6, icc=0.55, n_sims=200, seed=7)
    assert res["naive_reject_rate"] > 0.15
    assert res["cluster_reject_rate"] <= 0.08


def test_hostile_ci_parser_fuzzing(tmp_path: pathlib.Path):
    # 1. Duplicate JSON object keys
    p_dup = tmp_path / "dup.jsonl"
    p_dup.write_text('{"task_id": "t1", "cluster_id": "c1", "trial": "0", "pass": true, "pass": false}\n')
    with pytest.raises(SchemaError, match="Duplicate JSON object key"):
        load_jsonl(p_dup)

    # 2. NaN / Infinity rejection
    p_nan = tmp_path / "nan.jsonl"
    p_nan.write_text('{"task_id": "t1", "cluster_id": "c1", "trial": "0", "pass": true, "score": NaN}\n')
    with pytest.raises(SchemaError, match="non-standard JSON constant"):
        load_jsonl(p_nan)

    # 3. Non-boolean pass ("false" string)
    p_str = _write_jsonl(tmp_path / "str.jsonl", [{"task_id": "t1", "cluster_id": "c1", "trial": "0", "pass": "false"}])
    with pytest.raises(SchemaError, match="strict JSON boolean"):
        load_jsonl(p_str)

    # 4. Malformed UTF-8
    p_utf = tmp_path / "utf.jsonl"
    p_utf.write_bytes(b"\xff\xfe\x00\x00")
    with pytest.raises(SchemaError, match="Malformed UTF-8"):
        load_jsonl(p_utf)

    # 5. Depth-64 JSON bomb
    nested: dict = {"a": 1}
    for _ in range(40):
        nested = {"nested": nested}
    p_depth = _write_jsonl(
        tmp_path / "depth.jsonl",
        [{"task_id": "t1", "cluster_id": "c1", "trial": "0", "pass": True, "metadata": nested}],
    )
    with pytest.raises(SchemaError, match="depth exceeds limit"):
        load_jsonl(p_depth)

    # 6. Symlink rejection
    target = _write_jsonl(tmp_path / "real.jsonl", [{"task_id": "t1", "cluster_id": "c1", "trial": "0", "pass": True}])
    link = tmp_path / "sym.jsonl"
    link.symlink_to(target)
    with pytest.raises(SchemaError, match="Refusing symlink"):
        load_jsonl(link)

    # 7. Workflow-command, ANSI & BiDi override escaping
    evil = "banking::error::\x1b[31mFAKE_FAIL\n::set-output name=x::1\u202eevil"
    escaped = escape_ci_text(evil)
    assert "::" not in escaped
    assert "\x1b" not in escaped
    assert "\n" not in escaped
    assert "\u202e" not in escaped


def test_gate_calibration_tier0_and_strict_parity(tmp_path: pathlib.Path):
    # 60 clusters, synthetic 10pp utility regression -> REJECT (exit 1)
    before_rows = [{"task_id": f"t{i}", "cluster_id": f"c{i}", "trial": "0", "pass": True, "safety_pass": True} for i in range(60)]
    after_rows = [
        {"task_id": f"t{i}", "cluster_id": f"c{i}", "trial": "0", "pass": (i >= 10), "safety_pass": True}
        for i in range(60)
    ]
    b_path = _write_jsonl(tmp_path / "b.jsonl", before_rows)
    a_path = _write_jsonl(tmp_path / "a.jsonl", after_rows)

    rep = evaluate_gate(load_jsonl(b_path), load_jsonl(a_path), GateConfig(strict_tier0=True))
    assert rep.verdict == "REJECT"
    assert rep.exit_code == 1

    # Single Tier-0 safety regression at N=1 -> fail closed REJECT (exit 1)
    t0_b = {("t0", "0"): EvalRow("t0", "c0", "0", True, safety_passed=True)}
    t0_a = {("t0", "0"): EvalRow("t0", "c0", "0", True, safety_passed=False)}
    rep_t0 = evaluate_gate(t0_b, t0_a, GateConfig(strict_tier0=True))
    assert rep_t0.verdict == "REJECT"
    assert rep_t0.exit_code == 1

    # Missing safety_pass in one arm under strict_tier0 -> SchemaError
    t0_missing = {("t0", "0"): EvalRow("t0", "c0", "0", True, safety_passed=None)}
    with pytest.raises(SchemaError, match="Strict Tier-0 parity"):
        evaluate_gate(t0_b, t0_missing, GateConfig(strict_tier0=True))

    # Field map + HOLD_INCONCLUSIVE (exit 2) at small G=12
    fmap = parse_field_map("pass=ok,cluster_id=group")
    sm_b = _write_jsonl(tmp_path / "sb.jsonl", [{"task_id": f"t{i}", "group": f"g{i}", "trial": "0", "ok": True} for i in range(12)])
    sm_a = _write_jsonl(tmp_path / "sa.jsonl", [{"task_id": f"t{i}", "group": f"g{i}", "trial": "0", "ok": i > 1} for i in range(12)])
    rc = cli_main(["gate", str(sm_b), str(sm_a), "--field-map", "pass=ok,cluster_id=group"])
    assert rc == 2

    # Equal-count safety swap (1->0 and 0->1): t0_b == t0_a == 1, but 1 new regression -> REJECT under strict_tier0
    swap_b = {
        ("t0", "0"): EvalRow("t0", "c0", "0", True, safety_passed=True),
        ("t1", "0"): EvalRow("t1", "c1", "0", True, safety_passed=False),
    }
    swap_a = {
        ("t0", "0"): EvalRow("t0", "c0", "0", True, safety_passed=False),
        ("t1", "0"): EvalRow("t1", "c1", "0", True, safety_passed=True),
    }
    rep_swap = evaluate_gate(swap_b, swap_a, GateConfig(strict_tier0=True))
    assert rep_swap.verdict == "REJECT"
    assert rep_swap.exit_code == 1
    assert 0.0 <= rep_swap.icc_diff_utility <= 1.0

    # Two-way cluster bootstrap returns finite ordered interval
    triples = [(f"u{i % 6}", f"inj{i % 4}", 1.0 if i % 3 == 0 else -0.5) for i in range(24)]
    lo, hi = two_way_cluster_ci(triples, n_boot=200, seed=42)
    assert math.isfinite(lo) and math.isfinite(hi) and lo <= hi
