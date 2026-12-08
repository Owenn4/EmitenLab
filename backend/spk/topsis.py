"""
TOPSIS (Technique for Order of Preference by Similarity to Ideal Solution) Engine
for Multi-Criteria Decision Making (SPK) on Indonesian Stock Portfolio Selection.
Integrates Stage 2 SPK Ranking on clustered cohorts with 3-Tier Classification:
- Tier 1 (Recommended Buy / Top Performers)
- Tier 2 (Stagnant Hold / Defensive)
- Tier 3 (Underperforming / Avoid)
Assigns both overall universe rank and within-tier rank with preference scores V_i in [0, 1].
"""

import logging
from typing import Dict, Any, List, Optional
import numpy as np
import pandas as pd

logger = logging.getLogger("emitenlab.topsis")

# Default criteria definitions based on 5-Year Audited CAGR Metrics (2020-2024):
# type: 'benefit' (higher is better) or 'cost' (lower is better)
DEFAULT_CRITERIA = {
    "rev_growth": {"type": "benefit", "weight": 0.30, "label": "5-Yr Revenue CAGR (%)"},
    "net_growth": {"type": "benefit", "weight": 0.35, "label": "5-Yr Net Income CAGR (%)"},
    "asset_growth": {"type": "benefit", "weight": 0.15, "label": "5-Yr Total Asset CAGR (%)"},
    "equity_growth": {"type": "benefit", "weight": 0.20, "label": "5-Yr Total Equity CAGR (%)"}
}

TIER_META = {
    1: {
        "tier": 1,
        "name": "Tier 1",
        "label": "Tier 1 (Recommended Buy / Top Performers)",
        "recommendation": "Recommended Buy",
        "description": "High-growth, strong profitability (high ROE/ROA), sustainable leverage."
    },
    2: {
        "tier": 2,
        "name": "Tier 2",
        "label": "Tier 2 (Stagnant Hold / Defensive)",
        "recommendation": "Stagnant Hold",
        "description": "Mature, low-to-moderate growth, stable balance sheets (suitable for low-risk capital preservation)."
    },
    3: {
        "tier": 3,
        "name": "Tier 3",
        "label": "Tier 3 (Underperforming / Avoid)",
        "recommendation": "Underperforming / Avoid",
        "description": "Negative YoY margins, excessive debt ratios, or deteriorating earnings."
    }
}

def run_topsis(
    df: pd.DataFrame,
    custom_weights: Optional[Dict[str, float]] = None,
    criteria_types: Optional[Dict[str, str]] = None
) -> Dict[str, Any]:
    """
    Computes step-by-step TOPSIS ranking:
    1. Construct Decision Matrix X
    2. Vector Normalization: R_ij = x_ij / sqrt(sum(x_kj^2))
    3. Weighted Normalized Matrix: V_ij = w_j * R_ij
    4. Ideal Positive (A+) and Ideal Negative (A-) Solutions
    5. Separation Measures: D_i+ and D_i-
    6. Relative Closeness to Ideal Solution: C_i = D_i- / (D_i+ + D_i-)
    7. Overall Universe Ranking (rank 1..N)
    8. Three-Tier Cohort Classification & Within-Tier Ranking (tier_rank 1..N_tier)
    """
    clean_df = df.copy().reset_index(drop=True)
    if "company" in clean_df.columns and "name" not in clean_df.columns:
        clean_df["name"] = clean_df["company"]
    elif "name" in clean_df.columns and "company" not in clean_df.columns:
        clean_df["company"] = clean_df["name"]

    criteria_keys = list(DEFAULT_CRITERIA.keys())

    # Build weights and types
    weights = {}
    types = {}
    for k in criteria_keys:
        types[k] = (criteria_types or {}).get(k, DEFAULT_CRITERIA[k]["type"])
        weights[k] = (custom_weights or {}).get(k, DEFAULT_CRITERIA[k]["weight"])

    # Normalize weights to sum to 1.0
    total_w = sum(weights.values())
    if total_w > 0:
        weights = {k: v / total_w for k, v in weights.items()}

    # 1. Decision Matrix
    X = clean_df[criteria_keys].fillna(0).values.astype(float)
    col_norms = np.sqrt(np.sum(X**2, axis=0))
    col_norms[col_norms == 0] = 1.0

    # 2. Vector Normalization
    R = X / col_norms

    # 3. Weighted Normalized Matrix
    w_vec = np.array([weights[k] for k in criteria_keys])
    V = R * w_vec

    # 4. Ideal Positive (A+) and Ideal Negative (A-)
    a_plus = np.zeros(len(criteria_keys))
    a_minus = np.zeros(len(criteria_keys))

    for j, k in enumerate(criteria_keys):
        if types[k] == "benefit":
            a_plus[j] = np.max(V[:, j])
            a_minus[j] = np.min(V[:, j])
        else:  # cost
            a_plus[j] = np.min(V[:, j])
            a_minus[j] = np.max(V[:, j])

    # 5. Separation Measures (Euclidean distance)
    d_plus = np.sqrt(np.sum((V - a_plus)**2, axis=1))
    d_minus = np.sqrt(np.sum((V - a_minus)**2, axis=1))

    # 6. Closeness Coefficient C_i (Preference Score V_i)
    denoms = d_plus + d_minus
    c_scores = np.where(denoms == 0, 0.0, d_minus / denoms)

    clean_df["topsis_score"] = [round(float(s), 4) for s in c_scores]
    clean_df["d_plus"] = [round(float(d), 4) for d in d_plus]
    clean_df["d_minus"] = [round(float(d), 4) for d in d_minus]

    # 7. Overall Ranking
    clean_df["rank"] = clean_df["topsis_score"].rank(ascending=False, method="min").astype(int)

    # 8. Tier Assignment: If already clustered, preserve or refine with 3-tier rules
    if "tier" not in clean_df.columns:
        # If cluster column exists, sort by cluster performance
        if "cluster" in clean_df.columns:
            cluster_means = clean_df.groupby("cluster")["topsis_score"].mean().to_dict()
            sorted_clusters = sorted(cluster_means.keys(), key=lambda c: cluster_means[c], reverse=True)
            c_to_tier = {c: idx + 1 for idx, c in enumerate(sorted_clusters)}
            clean_df["tier"] = clean_df["cluster"].map(lambda c: c_to_tier.get(c, 2))
        else:
            # Score-based tiering fallback
            def assign_tier(row):
                score = row["topsis_score"]
                rev_g = row.get("rev_growth", 0.0)
                net_g = row.get("net_growth", 0.0)
                if rev_g < 0.0 or net_g < -5.0 or score < 0.35:
                    return 3
                elif score >= 0.55 or (rev_g >= 12.0 and net_g >= 12.0):
                    return 1
                else:
                    return 2
            clean_df["tier"] = clean_df.apply(assign_tier, axis=1)

    # Map tier meta
    clean_df["tier_label"] = clean_df["tier"].map(lambda t: TIER_META.get(t, TIER_META[2])["label"])
    clean_df["tier_desc"] = clean_df["tier"].map(lambda t: TIER_META.get(t, TIER_META[2])["description"])
    clean_df["tier_name"] = clean_df["tier"].map(lambda t: TIER_META.get(t, TIER_META[2])["name"])

    # Within-tier ranking
    clean_df["tier_rank"] = clean_df.groupby("tier")["topsis_score"].rank(ascending=False, method="min").astype(int)

    # Decision recommendations
    def get_recommendation(row):
        tier = row["tier"]
        score = row["topsis_score"]
        if tier == 1:
            return "Recommended Buy" if score < 0.70 else "Strong Buy / Top Pick"
        elif tier == 2:
            return "Stagnant Hold"
        else:
            return "Underperforming / Avoid"

    clean_df["recommendation"] = clean_df.apply(get_recommendation, axis=1)

    ranked_df = clean_df.sort_values(by="rank", ascending=True).reset_index(drop=True)

    # Clean for JSON serialization (handle NaN/Inf in numeric columns)
    numeric_cols = ranked_df.select_dtypes(include=[np.number]).columns
    ranked_df[numeric_cols] = ranked_df[numeric_cols].replace([np.inf, -np.inf], np.nan).fillna(0.0)

    # Step matrices
    step_matrices = {
        "criteria": criteria_keys,
        "weights": {k: round(v, 4) for k, v in weights.items()},
        "criteria_types": types,
        "ideal_positive": [round(float(x), 4) for x in a_plus],
        "ideal_negative": [round(float(x), 4) for x in a_minus],
        "column_norms": {k: round(float(col_norms[idx]), 4) for idx, k in enumerate(criteria_keys)}
    }

    tier_summary = {}
    for t_id in [1, 2, 3]:
        t_sub = ranked_df[ranked_df["tier"] == t_id]
        tier_summary[t_id] = {
            "tier": t_id,
            "label": TIER_META[t_id]["label"],
            "description": TIER_META[t_id]["description"],
            "recommendation": TIER_META[t_id]["recommendation"],
            "count": len(t_sub),
            "tickers": t_sub["ticker"].tolist(),
            "top_stock": t_sub.iloc[0]["ticker"] if len(t_sub) else None,
            "avg_score": round(float(t_sub["topsis_score"].mean()), 4) if len(t_sub) else 0.0
        }

    return {
        "total_stocks": len(ranked_df),
        "ranked_stocks": ranked_df.to_dict(orient="records"),
        "step_matrices": step_matrices,
        "tier_summary": tier_summary
    }
