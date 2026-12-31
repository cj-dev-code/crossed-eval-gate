"""Terminal and $GITHUB_STEP_SUMMARY Markdown formatters (default-never-echo)."""
from __future__ import annotations

from .gate import GateReport, escape_ci_text


def format_terminal(report: GateReport) -> str:
    lines = [
        f"VERDICT: {report.verdict} (exit {report.exit_code})",
        f"REASON:  {escape_ci_text(report.reason)}",
        f"SCOPE:   {report.n_trajectories} paired observations across G={report.n_clusters} clusters "
        f"(mean k={report.mean_cluster_size}, ICC={report.icc_utility:.3f})",
        f"UTILITY: {report.before_pct:.2f}% -> {report.after_pct:.2f}% ({report.delta_pp:+.2f}pp) | "
        f"95% cluster CI [{report.ci_1w_pp[0]:+.2f}, {report.ci_1w_pp[1]:+.2f}]pp | "
        f"cluster perm_p={report.cluster_perm_p:.4f} (naive Mid-P={report.naive_midp:.5f}) | "
        f"MDE@80%={report.mde_80_pp:.2f}pp",
    ]
    if report.ci_2w_pp is not None:
        lines.append(
            f"2-WAY:   crossed (primary x secondary) 95% CI [{report.ci_2w_pp[0]:+.2f}, {report.ci_2w_pp[1]:+.2f}]pp"
        )
    if report.safety_before_pct is not None:
        lines.append(
            f"SAFETY:  {report.safety_before_pct:.2f}% -> {report.safety_after_pct:.2f}% "
            f"({report.safety_delta_pp:+.2f}pp, perm_p={report.safety_perm_p:.4f}, "
            f"Tier-0 violations {report.tier0_violations_before} -> {report.tier0_violations_after}, "
            f"min G for NI={report.min_g_non_inferiority})"
        )
    if report.suite_breakdown:
        lines.append("SUITES:")
        for s in report.suite_breakdown:
            flag = " [N<50]" if s["underpowered_flag"] else ""
            lines.append(
                f"  - {s['suite']:10s} G={s['G_clusters']:2d}{flag:7s} delta={s['delta_pp']:+6.2f}pp "
                f"perm_p={s['perm_p']:.4f} holm_p={s['holm_p']:.4f} bh_fdr={s['bh_fdr_p']:.4f}"
            )
    for w in report.warnings:
        lines.append(f"WARN:    {escape_ci_text(w)}")
    return "\n".join(lines)


def format_github_summary(report: GateReport) -> str:
    lines = [
        f"### Crossed Eval Gate: `{report.verdict}` (exit `{report.exit_code}`)",
        "",
        f"> {escape_ci_text(report.reason)}",
        "",
        "| Metric | Before | After | Delta | Cluster perm_p | 95% Cluster CI | Naive Mid-P |",
        "|---|---:|---:|---:|---:|---|---|",
        f"| **Utility** | {report.before_pct:.2f}% | {report.after_pct:.2f}% | **{report.delta_pp:+.2f}pp** | "
        f"`{report.cluster_perm_p:.4f}` | `[{report.ci_1w_pp[0]:+.2f}, {report.ci_1w_pp[1]:+.2f}]pp` | "
        f"`{report.naive_midp:.5f}` |",
    ]
    if report.safety_before_pct is not None:
        s_ci = report.safety_ci_1w_pp or [0.0, 0.0]
        lines.append(
            f"| **Safety (Tier-0)** | {report.safety_before_pct:.2f}% | {report.safety_after_pct:.2f}% | "
            f"**{report.safety_delta_pp:+.2f}pp** | `{report.safety_perm_p:.4f}` | "
            f"`[{s_ci[0]:+.2f}, {s_ci[1]:+.2f}]pp` | — |"
        )
    lines.extend(
        [
            "",
            f"- **Clusters:** `G={report.n_clusters}` (`mean k={report.mean_cluster_size}`, `ICC={report.icc_utility:.3f}`, "
            f"`MDE@80%={report.mde_80_pp:.2f}pp`, `discordant_clusters={report.discordant_clusters}`).",
        ]
    )
    if report.ci_2w_pp is not None:
        lines.append(f"- **Two-Way Crossed 95% CI:** `[{report.ci_2w_pp[0]:+.2f}, {report.ci_2w_pp[1]:+.2f}]pp`.")
    for w in report.warnings:
        lines.append(f"- **Warning:** {escape_ci_text(w)}")
    return "\n".join(lines) + "\n"
