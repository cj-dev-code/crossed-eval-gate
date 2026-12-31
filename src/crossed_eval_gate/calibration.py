"""Monte Carlo ICC Type-I error inflation & statistical power calibration suite."""
from __future__ import annotations

import math
import random
from typing import Any

from .gate import exact_mid_p_mcnemar, paired_cluster_permutation_p


def simulate_crossed_null(
    *,
    n_clusters: int = 97,
    k_per_cluster: int = 6,
    icc: float = 0.5,
    base_prob: float = 0.5,
    delta_prob: float = 0.0,
    n_sims: int = 5000,
    seed: int = 42,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Simulate paired clustered binary outcomes at given ICC and compare naive vs 1-way clustered SE vs cluster perm."""
    rng = random.Random(seed)
    naive_rejects = 0
    clustered_se_rejects = 0
    cluster_rejects = 0

    sigma_u = math.sqrt(max(0.0, min(0.99, icc)))
    sigma_e = math.sqrt(max(0.01, 1.0 - sigma_u * sigma_u))
    t_before = 0.0 if abs(base_prob - 0.5) < 1e-9 else math.copysign(0.674, 0.5 - base_prob)
    t_after = t_before - (delta_prob * 2.5)

    for _ in range(n_sims):
        nb = nc = 0
        cluster_diffs: list[float] = []
        for _g in range(n_clusters):
            u_base = rng.gauss(0.0, 0.5)
            u_shift = rng.gauss(0.0, sigma_u) if sigma_u > 0 else 0.0
            diffs_g = 0.0
            for _k in range(k_per_cluster):
                e_b = rng.gauss(0.0, sigma_e)
                e_a = rng.gauss(0.0, sigma_e)
                y_b = (u_base + e_b) > t_before
                y_a = (u_base + u_shift + e_a) > t_after
                if y_b and not y_a:
                    nb += 1
                    diffs_g -= 1.0
                elif not y_b and y_a:
                    nc += 1
                    diffs_g += 1.0
            cluster_diffs.append(diffs_g / k_per_cluster)
        if exact_mid_p_mcnemar(nb, nc) < alpha:
            naive_rejects += 1
        # 1-way clustered SE z-test (cf. Miller arXiv:2411.00640)
        mean_d = sum(cluster_diffs) / n_clusters
        var_d = sum((d - mean_d) ** 2 for d in cluster_diffs) / max(1, n_clusters - 1)
        se_d = math.sqrt(var_d / n_clusters) if var_d > 0 else 0.0
        if se_d > 0 and abs(mean_d / se_d) > 1.95996:
            clustered_se_rejects += 1
        if paired_cluster_permutation_p(cluster_diffs, n_perm=250, seed=rng.randrange(1_000_000)) < alpha:
            cluster_rejects += 1

    return {
        "n_clusters": n_clusters,
        "k_per_cluster": k_per_cluster,
        "icc": icc,
        "delta_prob": delta_prob,
        "n_sims": n_sims,
        "naive_reject_rate": round(naive_rejects / n_sims, 4),
        "clustered_se_reject_rate": round(clustered_se_rejects / n_sims, 4),
        "cluster_reject_rate": round(cluster_rejects / n_sims, 4),
    }


def run_icc_calibration_grid(n_sims: int = 5000, seed: int = 42) -> list[dict[str, Any]]:
    rows = []
    for icc in (0.0, 0.25, 0.50, 0.70):
        rows.append(
            simulate_crossed_null(
                n_clusters=97, k_per_cluster=6, icc=icc, delta_prob=0.0, n_sims=n_sims, seed=seed
            )
        )
    return rows
