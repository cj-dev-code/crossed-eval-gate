"""Zero-dependency cluster-aware paired CI regression gate for multi-turn agent evaluations."""

from .gate import (
    GateConfig,
    GateReport,
    PairRecord,
    clopper_pearson_upper,
    compute_icc,
    escape_ci_text,
    evaluate_gate,
    exact_mid_p_mcnemar,
    holm_bonferroni,
    bh_fdr,
    load_jsonl,
    min_clusters_for_non_inferiority,
    paired_cluster_permutation_p,
    percentile_cluster_ci,
    two_way_cluster_ci,
)

__all__ = [
    "GateConfig",
    "GateReport",
    "PairRecord",
    "bh_fdr",
    "clopper_pearson_upper",
    "compute_icc",
    "escape_ci_text",
    "evaluate_gate",
    "exact_mid_p_mcnemar",
    "holm_bonferroni",
    "load_jsonl",
    "min_clusters_for_non_inferiority",
    "paired_cluster_permutation_p",
    "percentile_cluster_ci",
    "two_way_cluster_ci",
]
