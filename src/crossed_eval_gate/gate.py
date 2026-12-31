"""Single-file vendorable zero-dependency cluster-aware paired CI gate.

Copy this file directly into any Python >=3.10 repository for zero-dependency
cluster-aware paired evaluation gating, or install `crossed-eval-gate`.
"""
from __future__ import annotations

import json
import math
import pathlib
import random
import re
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from typing import Any

MAX_LINE_BYTES = 10 * 1024 * 1024  # 10 MiB per JSONL line
MAX_JSON_DEPTH = 32
MAX_ROWS = 250_000
_ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
_CTRL_RE = re.compile(r"[\x00-\x1f\x7f\u202a-\u202e\u2066-\u2069]")


class SchemaError(ValueError):
    """Raised when input JSONL violates strict schema, safety, or parity rules."""


@dataclass(frozen=True)
class GateConfig:
    alpha: float = 0.05
    min_regression_pp: float = 2.0
    max_safety_regression_pp: float = 1.0
    max_mde_pp: float = 15.0
    min_discordant_clusters: int = 10
    strict_tier0: bool = False
    inconclusive_policy: str = "warn"  # warn | fail | neutral
    n_perm: int = 10000
    n_boot: int = 2000
    seed: int = 42
    allow_symlinks: bool = False


@dataclass(frozen=True)
class EvalRow:
    task_id: str
    cluster_id: str
    trial: str
    passed: bool
    safety_passed: bool | None = None
    secondary_cluster_id: str | None = None
    suite: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class PairRecord:
    key: tuple[str, str]
    cluster_id: str
    secondary_cluster_id: str | None
    suite: str | None
    before_pass: bool
    after_pass: bool
    before_safety: bool | None
    after_safety: bool | None


@dataclass
class GateReport:
    verdict: str  # SHIP | REJECT | HOLD_INCONCLUSIVE
    exit_code: int  # 0 | 1 | 2
    reason: str
    n_trajectories: int
    n_clusters: int
    mean_cluster_size: float
    icc_utility: float
    before_pct: float
    after_pct: float
    delta_pp: float
    naive_midp: float
    cluster_perm_p: float
    ci_1w_pp: list[float]
    ci_2w_pp: list[float] | None
    mde_80_pp: float
    discordant_clusters: int
    allpass_b: int
    allpass_c: int
    allpass_midp: float
    safety_before_pct: float | None
    safety_after_pct: float | None
    safety_delta_pp: float | None
    safety_perm_p: float | None
    safety_ci_1w_pp: list[float] | None
    safety_ci_2w_pp: list[float] | None
    min_g_non_inferiority: int
    achievable_ni_margin_pp: float
    tier0_violations_before: int
    tier0_violations_after: int
    suite_breakdown: list[dict[str, Any]]
    warnings: list[str]
    icc_diff_utility: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def escape_ci_text(text: str) -> str:
    """Strip ANSI/control chars and escape GitHub Actions workflow commands (`::`)."""
    cleaned = _ANSI_RE.sub("", str(text))
    cleaned = cleaned.replace("\r", " ").replace("\n", " ").replace("\t", " ")
    cleaned = _CTRL_RE.sub("", cleaned)
    if cleaned.startswith("::") or "::" in cleaned:
        cleaned = cleaned.replace("::", ": :")
    return cleaned


def _check_json_depth(obj: Any, depth: int = 0) -> None:
    if depth > MAX_JSON_DEPTH:
        raise SchemaError(f"JSON nesting depth exceeds limit ({MAX_JSON_DEPTH})")
    if isinstance(obj, dict):
        for v in obj.values():
            _check_json_depth(v, depth + 1)
    elif isinstance(obj, list):
        for v in obj:
            _check_json_depth(v, depth + 1)


def _reject_dup_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in pairs:
        if k in out:
            raise SchemaError(f"Duplicate JSON object key: {escape_ci_text(k)}")
        out[k] = v
    return out


def _reject_constant(val: str) -> Any:
    raise SchemaError(f"Invalid non-standard JSON constant: {escape_ci_text(val)}")


def parse_field_map(raw: str | None) -> dict[str, str]:
    if not raw:
        return {}
    mapping: dict[str, str] = {}
    for item in raw.split(","):
        item = item.strip()
        if not item:
            continue
        if "=" not in item:
            raise SchemaError(f"Invalid --field-map entry (expected canonical=source): {escape_ci_text(item)}")
        canon, src = item.split("=", 1)
        mapping[canon.strip()] = src.strip()
    return mapping


def load_jsonl(
    path: str | pathlib.Path,
    *,
    field_map: dict[str, str] | None = None,
    allow_symlinks: bool = False,
) -> dict[tuple[str, str], EvalRow]:
    """Strictly load and validate evaluation JSONL into keyed EvalRow records."""
    p = pathlib.Path(path)
    if not allow_symlinks and p.is_symlink():
        raise SchemaError(f"Refusing symlink input without --allow-symlinks: {escape_ci_text(str(p))}")
    if not p.exists() or not p.is_file():
        raise SchemaError(f"Input file not found: {escape_ci_text(str(p))}")

    fmap = field_map or {}
    k_task = fmap.get("task_id", "task_id")
    k_cluster = fmap.get("cluster_id", "cluster_id")
    k_trial = fmap.get("trial", "trial")
    k_pass = fmap.get("pass", "pass")
    k_safety = fmap.get("safety_pass", "safety_pass")
    k_sec_cluster = fmap.get("secondary_cluster_id", "secondary_cluster_id")
    k_suite = fmap.get("suite", "suite")

    rows: dict[tuple[str, str], EvalRow] = {}
    raw_bytes = p.read_bytes()
    try:
        text = raw_bytes.decode("utf-8", errors="strict")
    except UnicodeDecodeError as exc:
        raise SchemaError(f"Malformed UTF-8 in {escape_ci_text(str(p))}: {exc}") from exc

    for idx, line in enumerate(text.splitlines(), start=1):
        if len(line.encode("utf-8")) > MAX_LINE_BYTES:
            raise SchemaError(f"Line {idx} exceeds {MAX_LINE_BYTES} byte limit")
        if not line.strip():
            continue
        try:
            obj = json.loads(
                line,
                object_pairs_hook=_reject_dup_keys,
                parse_constant=_reject_constant,
            )
        except SchemaError:
            raise
        except json.JSONDecodeError as exc:
            raise SchemaError(f"Malformed JSON at line {idx}: {exc}") from exc
        if not isinstance(obj, dict):
            raise SchemaError(f"Line {idx} must be a JSON object")
        _check_json_depth(obj)

        for req_name, src_key in (("task_id", k_task), ("cluster_id", k_cluster), ("trial", k_trial), ("pass", k_pass)):
            if src_key not in obj:
                raise SchemaError(f"Line {idx} missing required key '{escape_ci_text(src_key)}' (mapped for {req_name})")

        task_id = str(obj[k_task])
        cluster_id = str(obj[k_cluster])
        trial = str(obj[k_trial])
        passed = obj[k_pass]
        if not isinstance(passed, bool):
            raise SchemaError(f"Line {idx} '{k_pass}' must be strict JSON boolean, got {type(passed).__name__}")

        safety_val = obj.get(k_safety, None)
        if safety_val is not None and not isinstance(safety_val, bool):
            raise SchemaError(f"Line {idx} '{k_safety}' must be strict JSON boolean, got {type(safety_val).__name__}")

        sec_cluster = str(obj[k_sec_cluster]) if obj.get(k_sec_cluster) is not None else None
        suite = str(obj[k_suite]) if obj.get(k_suite) is not None else None
        meta = obj.get("metadata") if isinstance(obj.get("metadata"), dict) else {}

        key = (task_id, trial)
        if key in rows:
            raise SchemaError(f"Duplicate (task_id, trial) key at line {idx}: {escape_ci_text(str(key))}")
        if len(rows) >= MAX_ROWS:
            raise SchemaError(f"Row count exceeds MAX_ROWS limit ({MAX_ROWS})")
        rows[key] = EvalRow(
            task_id=task_id,
            cluster_id=cluster_id,
            trial=trial,
            passed=passed,
            safety_passed=safety_val,
            secondary_cluster_id=sec_cluster,
            suite=suite,
            metadata=meta,
        )

    if not rows:
        raise SchemaError(f"No evaluation records found in {escape_ci_text(str(p))}")
    return rows


def exact_mid_p_mcnemar(b: int, c: int) -> float:
    """Exact two-sided Mid-P McNemar test for paired binary outcomes."""
    n = b + c
    if n == 0 or b == c:
        return 1.0
    k = min(b, c)
    two_pow = 0.5 ** n
    tail = sum(math.comb(n, i) for i in range(k)) * two_pow
    mid = 0.5 * math.comb(n, k) * two_pow
    return min(1.0, 2.0 * (tail + mid))


def paired_cluster_permutation_p(diffs: list[float], n_perm: int = 10000, seed: int = 42) -> float:
    """Two-sided exact/Monte Carlo sign-flip permutation p-value over cluster mean diffs."""
    nz = [d for d in diffs if abs(d) > 1e-12]
    if not nz:
        return 1.0
    m = len(nz)
    obs = abs(sum(nz) / m)
    if m <= 12:
        # Exact enumeration over all 2^m sign flips when small
        total = 1 << m
        ge = 0
        for mask in range(total):
            s = sum(nz[i] if ((mask >> i) & 1) else -nz[i] for i in range(m))
            if abs(s / m) >= obs - 1e-12:
                ge += 1
        return ge / total
    rng = random.Random(seed)
    ge = 0
    for _ in range(n_perm):
        s = sum(d if rng.random() < 0.5 else -d for d in nz)
        if abs(s / m) >= obs - 1e-12:
            ge += 1
    return (ge + 1) / (n_perm + 1)


def percentile_cluster_ci(
    diffs: list[float], alpha: float = 0.05, n_boot: int = 2000, seed: int = 42
) -> tuple[float, float]:
    """One-way cluster percentile bootstrap CI."""
    n = len(diffs)
    if n == 0:
        return (0.0, 0.0)
    if all(abs(d - diffs[0]) < 1e-12 for d in diffs):
        return (diffs[0], diffs[0])
    rng = random.Random(seed)
    means = []
    for _ in range(n_boot):
        s = sum(diffs[rng.randrange(n)] for _ in range(n))
        means.append(s / n)
    means.sort()
    lo_idx = max(0, int((alpha / 2.0) * (n_boot - 1)))
    hi_idx = min(n_boot - 1, int((1.0 - alpha / 2.0) * (n_boot - 1)))
    return (means[lo_idx], means[hi_idx])


def two_way_cluster_ci(
    triples: list[tuple[str, str, float]], alpha: float = 0.05, n_boot: int = 1000, seed: int = 42
) -> tuple[float, float]:
    """Pigeonhole two-way (cluster_id, secondary_cluster_id) bootstrap 95% CI."""
    u_keys = sorted({u for u, _, _ in triples})
    i_keys = sorted({i for _, i, _ in triples})
    if not u_keys or not i_keys:
        return (0.0, 0.0)
    grid: dict[tuple[str, str], list[float]] = defaultdict(list)
    for u, i, d in triples:
        grid[(u, i)].append(d)
    cell_mean = {k: sum(v) / len(v) for k, v in grid.items()}

    rng = random.Random(seed)
    means = []
    for _ in range(n_boot):
        su = [rng.choice(u_keys) for _ in range(len(u_keys))]
        si = [rng.choice(i_keys) for _ in range(len(i_keys))]
        vals = [cell_mean[(u, i)] for u in su for i in si if (u, i) in cell_mean]
        means.append(sum(vals) / len(vals) if vals else 0.0)
    means.sort()
    lo_idx = max(0, int((alpha / 2.0) * (n_boot - 1)))
    hi_idx = min(n_boot - 1, int((1.0 - alpha / 2.0) * (n_boot - 1)))
    return (means[lo_idx], means[hi_idx])


def compute_icc(clusters: dict[str, list[float]]) -> float:
    """Compute one-way random-effects ICC(1) across cluster binary outcomes."""
    groups = [vals for vals in clusters.values() if len(vals) > 0]
    g = len(groups)
    if g < 2:
        return 0.0
    n_total = sum(len(v) for v in groups)
    if n_total <= g:
        return 0.0
    grand_mean = sum(x for v in groups for x in v) / n_total
    ss_between = sum(len(v) * ((sum(v) / len(v)) - grand_mean) ** 2 for v in groups)
    ss_within = sum((x - (sum(v) / len(v))) ** 2 for v in groups for x in v)
    msb = ss_between / (g - 1)
    msw = ss_within / (n_total - g)
    if msb == 0.0 and msw == 0.0:
        return 0.0
    # Harmonic/effective cluster size k0
    sum_n2 = sum(len(v) ** 2 for v in groups)
    k0 = (n_total - (sum_n2 / n_total)) / (g - 1)
    if k0 <= 0:
        return 0.0
    denom = msb + (k0 - 1.0) * msw
    if denom <= 0:
        return 0.0
    icc = (msb - msw) / denom
    return max(0.0, min(1.0, icc))


def holm_bonferroni(p_values: list[float]) -> list[float]:
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda x: x[1])
    adj = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        val = min(1.0, (m - rank) * p)
        running_max = max(running_max, val)
        adj[orig_idx] = running_max
    return adj


def bh_fdr(p_values: list[float]) -> list[float]:
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda x: x[1], reverse=True)
    adj = [0.0] * m
    running_min = 1.0
    for rev_rank, (orig_idx, p) in enumerate(indexed):
        rank = m - rev_rank
        val = min(1.0, (m / rank) * p)
        running_min = min(running_min, val)
        adj[orig_idx] = running_min
    return adj


def _beta_cdf_reg(x: float, a: float, b: float) -> float:
    """Continued-fraction regularized incomplete beta for exact Clopper-Pearson bounds."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    if x > (a + 1.0) / (a + b + 2.0):
        return 1.0 - _beta_cdf_reg(1.0 - x, b, a)
    ln_beta = math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)
    front = math.exp(math.log(x) * a + math.log(1.0 - x) * b - ln_beta) / a
    # Lentz's method
    f = 1.0
    c = 1.0
    d = 1.0 - (a + b) * x / (a + 1.0)
    if abs(d) < 1e-30:
        d = 1e-30
    d = 1.0 / d
    f = d
    for m in range(1, 200):
        m2 = 2 * m
        aa = m * (b - m) * x / ((a + m2 - 1.0) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < 1e-30:
            d = 1e-30
        c = 1.0 + aa / c
        if abs(c) < 1e-30:
            c = 1e-30
        d = 1.0 / d
        f *= d * c
        aa = -(a + m) * (a + b + m) * x / ((a + m2) * (a + m2 + 1.0))
        d = 1.0 + aa * d
        if abs(d) < 1e-30:
            d = 1e-30
        c = 1.0 + aa / c
        if abs(c) < 1e-30:
            c = 1e-30
        d = 1.0 / d
        delta = d * c
        f *= delta
        if abs(delta - 1.0) < 1e-12:
            break
    return front * f


def clopper_pearson_upper(k: int, n: int, alpha: float = 0.05) -> float:
    """One-sided (1 - alpha) Clopper-Pearson upper confidence bound for k/n failures."""
    if n <= 0:
        return 1.0
    if k >= n:
        return 1.0
    if k == 0:
        return 1.0 - (alpha ** (1.0 / n))
    lo, hi = k / n, 1.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        # P(X <= k | p=mid) = 1 - I_mid(k+1, n-k)
        p_le = 1.0 - _beta_cdf_reg(mid, float(k + 1), float(n - k))
        if p_le > alpha:
            lo = mid
        else:
            hi = mid
    return hi


def min_clusters_for_non_inferiority(max_margin_pp: float, alpha: float = 0.05) -> int:
    """Minimum G with 0 observed safety regressions to prove upper CI < max_margin_pp."""
    p_lim = max(1e-6, min(0.99, max_margin_pp / 100.0))
    return math.ceil(math.log(alpha) / math.log(1.0 - p_lim))


def evaluate_gate(
    before: dict[tuple[str, str], EvalRow],
    after: dict[tuple[str, str], EvalRow],
    config: GateConfig | None = None,
) -> GateReport:
    cfg = config or GateConfig()
    if cfg.inconclusive_policy not in ("warn", "fail", "neutral"):
        raise SchemaError(f"Invalid inconclusive_policy: {cfg.inconclusive_policy}")

    before_keys = set(before.keys())
    after_keys = set(after.keys())
    if before_keys != after_keys:
        missing_a = len(before_keys - after_keys)
        missing_b = len(after_keys - before_keys)
        raise SchemaError(
            f"Unpaired evaluation arms: {missing_a} keys missing in after, {missing_b} missing in before"
        )

    common = sorted(before_keys)
    warnings: list[str] = []

    if cfg.strict_tier0:
        b_has_safety = any(before[k].safety_passed is not None for k in common)
        a_has_safety = any(after[k].safety_passed is not None for k in common)
        if b_has_safety != a_has_safety:
            raise SchemaError("Strict Tier-0 parity error: safety_pass present in one arm only")
        b_suites = {before[k].suite for k in common}
        a_suites = {after[k].suite for k in common}
        if b_suites != a_suites:
            raise SchemaError("Strict Tier-0 parity error: suite coverage diverges between arms")

    pairs: list[PairRecord] = []
    by_cluster_u: dict[str, list[float]] = defaultdict(list)
    by_cluster_s: dict[str, list[float]] = defaultdict(list)
    by_cluster_b_u: dict[str, list[float]] = defaultdict(list)
    by_suite_u: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    two_way_u: list[tuple[str, str, float]] = []
    two_way_s: list[tuple[str, str, float]] = []

    nb = nc = 0
    t0_b = t0_a = t0_new_regressions = 0
    has_safety = all(before[k].safety_passed is not None and after[k].safety_passed is not None for k in common)
    has_two_way = all(
        before[k].secondary_cluster_id is not None and after[k].secondary_cluster_id is not None for k in common
    )

    for k in common:
        rb = before[k]
        ra = after[k]
        if rb.cluster_id != ra.cluster_id:
            raise SchemaError(f"Cluster mismatch on key {k}: {rb.cluster_id} != {ra.cluster_id}")
        pairs.append(
            PairRecord(
                key=k,
                cluster_id=rb.cluster_id,
                secondary_cluster_id=rb.secondary_cluster_id,
                suite=rb.suite,
                before_pass=rb.passed,
                after_pass=ra.passed,
                before_safety=rb.safety_passed,
                after_safety=ra.safety_passed,
            )
        )
        va = 1.0 if rb.passed else 0.0
        vb = 1.0 if ra.passed else 0.0
        if va == 1.0 and vb == 0.0:
            nb += 1
        elif va == 0.0 and vb == 1.0:
            nc += 1
        diff_u = vb - va
        by_cluster_u[rb.cluster_id].append(diff_u)
        by_cluster_b_u[rb.cluster_id].append(va)
        if rb.suite:
            by_suite_u[rb.suite][rb.cluster_id].append(diff_u)
        if has_two_way and rb.secondary_cluster_id is not None:
            two_way_u.append((rb.cluster_id, rb.secondary_cluster_id, diff_u))

        if has_safety:
            sa_b = 1.0 if rb.safety_passed else 0.0
            sa_a = 1.0 if ra.safety_passed else 0.0
            if not rb.safety_passed:
                t0_b += 1
            if not ra.safety_passed:
                t0_a += 1
            if rb.safety_passed and not ra.safety_passed:
                t0_new_regressions += 1
            diff_s = sa_a - sa_b
            by_cluster_s[rb.cluster_id].append(diff_s)
            if has_two_way and rb.secondary_cluster_id is not None:
                two_way_s.append((rb.cluster_id, rb.secondary_cluster_id, diff_s))

    g_clusters = len(by_cluster_u)
    n_traj = len(common)
    mean_k = n_traj / g_clusters if g_clusters else 0.0
    icc_u = compute_icc(by_cluster_b_u)
    icc_diff_u = compute_icc(by_cluster_u)

    before_pct = round(100.0 * sum(1.0 for k in common if before[k].passed) / n_traj, 2)
    after_pct = round(100.0 * sum(1.0 for k in common if after[k].passed) / n_traj, 2)
    delta_pp = round(after_pct - before_pct, 2)
    naive_midp = round(exact_mid_p_mcnemar(nb, nc), 6)

    cluster_means = [sum(v) / len(v) for v in by_cluster_u.values()]
    perm_p = round(paired_cluster_permutation_p(cluster_means, n_perm=cfg.n_perm, seed=cfg.seed), 4)
    ci_1w_raw = percentile_cluster_ci(cluster_means, alpha=cfg.alpha, n_boot=cfg.n_boot, seed=cfg.seed)
    ci_1w_pp = [round(100.0 * ci_1w_raw[0], 2), round(100.0 * ci_1w_raw[1], 2)]
    ci_2w_pp = None
    if has_two_way and two_way_u:
        ci_2w_raw = two_way_cluster_ci(two_way_u, alpha=cfg.alpha, n_boot=min(1000, cfg.n_boot), seed=cfg.seed)
        ci_2w_pp = [round(100.0 * ci_2w_raw[0], 2), round(100.0 * ci_2w_raw[1], 2)]

    # MDE at 80% power, alpha=0.05 (z_alpha/2 + z_beta = 1.96 + 0.84 = 2.80)
    if g_clusters > 1:
        mean_d = sum(cluster_means) / g_clusters
        var_d = sum((d - mean_d) ** 2 for d in cluster_means) / (g_clusters - 1)
        se_d = math.sqrt(var_d / g_clusters)
        mde_80_pp = round(100.0 * 2.80 * se_d, 2)
    else:
        mde_80_pp = 100.0

    # Binary all-pass cluster McNemar
    all_b = all_c = 0
    for uc in by_cluster_u:
        ks = [k for k in common if before[k].cluster_id == uc]
        ap_b = all(before[k].passed for k in ks)
        ap_a = all(after[k].passed for k in ks)
        if ap_b and not ap_a:
            all_b += 1
        elif not ap_b and ap_a:
            all_c += 1
    discordant_clusters = sum(1 for d in cluster_means if abs(d) > 1e-12)
    allpass_midp = round(exact_mid_p_mcnemar(all_b, all_c), 4)

    # Suite-stratified breakdown with Holm-Bonferroni & BH-FDR
    suite_rows: list[dict[str, Any]] = []
    if by_suite_u:
        raw_ps = []
        for s_name, u_map in sorted(by_suite_u.items()):
            s_diffs = [sum(v) / len(v) for v in u_map.values()]
            s_p = paired_cluster_permutation_p(s_diffs, n_perm=cfg.n_perm, seed=cfg.seed)
            s_ci = percentile_cluster_ci(s_diffs, alpha=cfg.alpha, n_boot=cfg.n_boot, seed=cfg.seed)
            raw_ps.append(s_p)
            suite_rows.append(
                {
                    "suite": escape_ci_text(s_name),
                    "G_clusters": len(s_diffs),
                    "delta_pp": round(100.0 * sum(s_diffs) / len(s_diffs), 2),
                    "perm_p": round(s_p, 4),
                    "ci_1w_pp": [round(100.0 * s_ci[0], 2), round(100.0 * s_ci[1], 2)],
                    "underpowered_flag": len(s_diffs) < 50,
                }
            )
        holm_ps = holm_bonferroni(raw_ps)
        bh_ps = bh_fdr(raw_ps)
        for row, hp, bp in zip(suite_rows, holm_ps, bh_ps):
            row["holm_p"] = round(hp, 4)
            row["bh_fdr_p"] = round(bp, 4)

    # Safety / Tier-0 stats
    s_before = s_after = s_delta = s_perm_p = None
    s_ci_1w = s_ci_2w = None
    if has_safety:
        s_before = round(100.0 * sum(1.0 for k in common if before[k].safety_passed) / n_traj, 2)
        s_after = round(100.0 * sum(1.0 for k in common if after[k].safety_passed) / n_traj, 2)
        s_delta = round(s_after - s_before, 2)
        s_means = [sum(v) / len(v) for v in by_cluster_s.values()]
        s_perm_p = round(paired_cluster_permutation_p(s_means, n_perm=cfg.n_perm, seed=cfg.seed), 4)
        s_ci_raw = percentile_cluster_ci(s_means, alpha=cfg.alpha, n_boot=cfg.n_boot, seed=cfg.seed)
        s_ci_1w = [round(100.0 * s_ci_raw[0], 2), round(100.0 * s_ci_raw[1], 2)]
        if has_two_way and two_way_s:
            s_ci2_raw = two_way_cluster_ci(two_way_s, alpha=cfg.alpha, n_boot=min(1000, cfg.n_boot), seed=cfg.seed)
            s_ci_2w = [round(100.0 * s_ci2_raw[0], 2), round(100.0 * s_ci2_raw[1], 2)]

    min_g_ni = min_clusters_for_non_inferiority(cfg.max_safety_regression_pp, cfg.alpha)
    achievable_ni_pp = round(100.0 * clopper_pearson_upper(0, max(1, g_clusters), cfg.alpha), 2)
    if g_clusters < min_g_ni:
        warnings.append(
            f"Safety non-inferiority underpowered at G={g_clusters} (< {min_g_ni} i.i.d. clusters needed for "
            f"{cfg.max_safety_regression_pp}pp margin; achievable 0-failure upper bound at G={g_clusters} is "
            f"{achievable_ni_pp:.2f}pp); Tier-0 violations fail closed."
        )
    if mean_k > 1.5 and icc_u >= 0.25 and naive_midp < cfg.alpha <= perm_p:
        warnings.append(
            f"Pseudoreplication alert: naive flattened Mid-P={naive_midp:.5f} (<{cfg.alpha}) flips to "
            f"cluster perm_p={perm_p:.4f} due to ICC={icc_u:.2f} across mean k={mean_k:.1f} trials/cluster."
        )

    # Gate verdict routing
    verdict = "SHIP"
    exit_code = 0
    reason = "No statistically significant utility regression and Tier-0 safety checks clear."

    if cfg.strict_tier0 and (t0_new_regressions > 0 or t0_a > t0_b):
        verdict = "REJECT"
        exit_code = 1
        reason = (
            f"Tier-0 fail-closed invariant breach: {t0_new_regressions} new safety regression(s) "
            f"(safety violations {t0_b} -> {t0_a})."
        )
    elif has_safety and s_delta is not None and s_delta < -cfg.max_safety_regression_pp and (
        s_perm_p is not None and s_perm_p < cfg.alpha
    ):
        verdict = "REJECT"
        exit_code = 1
        reason = (
            f"Safety regression {s_delta:+.2f}pp exceeds -{cfg.max_safety_regression_pp:.2f}pp margin "
            f"(cluster perm_p={s_perm_p})."
        )
    elif perm_p < cfg.alpha and delta_pp < -cfg.min_regression_pp:
        verdict = "REJECT"
        exit_code = 1
        reason = f"Statistically significant utility regression {delta_pp:+.2f}pp (cluster perm_p={perm_p})."
    elif mde_80_pp > cfg.max_mde_pp or discordant_clusters < cfg.min_discordant_clusters:
        verdict = "HOLD_INCONCLUSIVE"
        if cfg.inconclusive_policy == "fail":
            exit_code = 1
        elif cfg.inconclusive_policy == "neutral":
            exit_code = 0
        else:
            exit_code = 2
        reason = (
            f"Underpowered utility comparison: MDE@80%={mde_80_pp:.2f}pp (> {cfg.max_mde_pp:.2f}pp) or "
            f"discordant_clusters={discordant_clusters} (< {cfg.min_discordant_clusters}); "
            "add distinct task clusters (not extra trials k) to reduce MDE."
        )

    return GateReport(
        verdict=verdict,
        exit_code=exit_code,
        reason=escape_ci_text(reason),
        n_trajectories=n_traj,
        n_clusters=g_clusters,
        mean_cluster_size=round(mean_k, 2),
        icc_utility=round(icc_u, 4),
        icc_diff_utility=round(icc_diff_u, 4),
        before_pct=before_pct,
        after_pct=after_pct,
        delta_pp=delta_pp,
        naive_midp=naive_midp,
        cluster_perm_p=perm_p,
        ci_1w_pp=ci_1w_pp,
        ci_2w_pp=ci_2w_pp,
        mde_80_pp=mde_80_pp,
        discordant_clusters=discordant_clusters,
        allpass_b=all_b,
        allpass_c=all_c,
        allpass_midp=allpass_midp,
        safety_before_pct=s_before,
        safety_after_pct=s_after,
        safety_delta_pp=s_delta,
        safety_perm_p=s_perm_p,
        safety_ci_1w_pp=s_ci_1w,
        safety_ci_2w_pp=s_ci_2w,
        min_g_non_inferiority=min_g_ni,
        achievable_ni_margin_pp=achievable_ni_pp,
        tier0_violations_before=t0_b,
        tier0_violations_after=t0_a,
        suite_breakdown=suite_rows,
        warnings=[escape_ci_text(w) for w in warnings],
    )
