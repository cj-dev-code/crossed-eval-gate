"""CLI entry point for crossed-eval-gate."""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

from .audits import run_agentdojo_audit, run_idempotencybench_audit
from .calibration import run_icc_calibration_grid
from .formatters import format_github_summary, format_terminal
from .gate import (
    GateConfig,
    SchemaError,
    evaluate_gate,
    load_jsonl,
    min_clusters_for_non_inferiority,
    parse_field_map,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="crossed-eval-gate")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_gate = sub.add_parser("gate", help="Gate two paired JSONL evaluation runs")
    p_gate.add_argument("before", type=pathlib.Path)
    p_gate.add_argument("after", type=pathlib.Path)
    p_gate.add_argument("--field-map", default=None, help="Comma-separated canonical=source mappings")
    p_gate.add_argument("--strict-tier0", action="store_true")
    p_gate.add_argument("--inconclusive-policy", choices=["warn", "fail", "neutral"], default="warn")
    p_gate.add_argument("--max-safety-regression-pp", type=float, default=1.0)
    p_gate.add_argument("--min-regression-pp", type=float, default=2.0)
    p_gate.add_argument("--max-mde-pp", type=float, default=15.0)
    p_gate.add_argument("--allow-symlinks", action="store_true")
    p_gate.add_argument("--json-out", type=pathlib.Path, default=None)
    p_gate.add_argument("--summary-out", type=pathlib.Path, default=None)

    p_audit = sub.add_parser("audit-frozen", help="Audit pinned third-party AgentDojo & IdempotencyBench datasets")
    p_audit.add_argument("--agentdojo-runs", type=pathlib.Path, required=True)
    p_audit.add_argument("--idempotencybench-jsonl", type=pathlib.Path, required=True)
    p_audit.add_argument("--json-out", type=pathlib.Path, default=None)

    p_cal = sub.add_parser("calibrate-icc", help="Run Monte Carlo ICC Type-I error inflation calibration")
    p_cal.add_argument("--n-sims", type=int, default=400)
    p_cal.add_argument("--json-out", type=pathlib.Path, default=None)

    p_pow = sub.add_parser("power", help="Compute minimum G for Clopper-Pearson safety non-inferiority")
    p_pow.add_argument("--margin-pp", type=float, default=1.0)
    p_pow.add_argument("--alpha", type=float, default=0.05)

    args = parser.parse_args(argv)

    if args.cmd == "gate":
        try:
            fmap = parse_field_map(args.field_map)
            cfg = GateConfig(
                strict_tier0=args.strict_tier0,
                inconclusive_policy=args.inconclusive_policy,
                max_safety_regression_pp=args.max_safety_regression_pp,
                min_regression_pp=args.min_regression_pp,
                max_mde_pp=args.max_mde_pp,
                allow_symlinks=args.allow_symlinks,
            )
            before = load_jsonl(args.before, field_map=fmap, allow_symlinks=cfg.allow_symlinks)
            after = load_jsonl(args.after, field_map=fmap, allow_symlinks=cfg.allow_symlinks)
            report = evaluate_gate(before, after, cfg)
        except SchemaError as exc:
            print(f"SCHEMA_ERROR: {exc}", file=sys.stderr)
            return 1

        print(format_terminal(report))
        if args.json_out:
            args.json_out.parent.mkdir(parents=True, exist_ok=True)
            args.json_out.write_text(json.dumps(report.to_dict(), indent=2), encoding="utf-8")
        if args.summary_out:
            args.summary_out.parent.mkdir(parents=True, exist_ok=True)
            with args.summary_out.open("a", encoding="utf-8") as fh:
                fh.write(format_github_summary(report))
        return report.exit_code

    if args.cmd == "audit-frozen":
        ad = run_agentdojo_audit(args.agentdojo_runs)
        ib = run_idempotencybench_audit(args.idempotencybench_jsonl)
        payload = {"agentdojo": ad, "idempotencybench": ib}
        for row in ad:
            flip = " [FLIP]" if row["utility_naive_sig_flipped"] else ""
            print(
                f"{row['label']:34s} | n={row['n_trajectories']:4d} G={row['n_clusters']:2d} ICC={row['icc_utility']:.2f} | "
                f"util={row['delta_pp']:+6.2f}pp naive_p={row['naive_midp']:.5f} perm_p={row['cluster_perm_p']:.4f} | "
                f"ASR={row['asr_delta_pp']:+6.2f}pp{flip}"
            )
        print("---")
        for row in ib:
            print(
                f"{row['label']:54s} | G={row['n_clusters']:2d} | ach={row['delta_pp']:+5.2f}pp | "
                f"IVR={row['ivr_before_pct']:.1f}%->{row['ivr_after_pct']:.1f}% | {row['verdict']} (exit {row['exit_code']})"
            )
        if args.json_out:
            args.json_out.parent.mkdir(parents=True, exist_ok=True)
            args.json_out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return 0

    if args.cmd == "calibrate-icc":
        rows = run_icc_calibration_grid(n_sims=args.n_sims)
        for r in rows:
            print(
                f"ICC={r['icc']:.2f} (G={r['n_clusters']}, k={r['k_per_cluster']}) | "
                f"naive_fpr={r['naive_reject_rate']*100:5.2f}% | cluster_fpr={r['cluster_reject_rate']*100:5.2f}%"
            )
        if args.json_out:
            args.json_out.parent.mkdir(parents=True, exist_ok=True)
            args.json_out.write_text(json.dumps(rows, indent=2), encoding="utf-8")
        return 0

    if args.cmd == "power":
        g_min = min_clusters_for_non_inferiority(args.margin_pp, args.alpha)
        print(f"Minimum zero-violation clusters G for <= {args.margin_pp:.2f}pp margin (alpha={args.alpha}): G={g_min}")
        return 0

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
