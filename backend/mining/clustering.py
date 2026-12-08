"""
Clustering and Dimensionality Reduction module for EmitenLab.
Implements K-Means clustering (k=3), PCA (2D & 3D), Elbow Method, and Silhouette Analysis
with 3-Tier Classification for IDX non-financial equities:
- Tier 1 (Recommended Buy / Top Performers): High-growth, strong profitability, sustainable leverage.
- Tier 2 (Stagnant Hold / Defensive): Mature, low-to-moderate growth, stable balance sheets.
- Tier 3 (Underperforming / Avoid): Negative YoY margins, excessive debt ratios, deteriorating earnings.
"""

import logging
from typing import Dict, Any, List, Optional
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score, silhouette_samples

logger = logging.getLogger("emitenlab.clustering")

CLUSTER_FEATURES = ["rev_growth", "net_growth", "asset_growth", "equity_growth"]

TIER_DEFINITIONS = {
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

def compute_elbow_and_silhouette(
    df: pd.DataFrame,
    features: Optional[List[str]] = None,
    k_min: int = 2,
    k_max: int = 8
) -> Dict[str, Any]:
    """
    Computes Elbow (inertia) and Silhouette score curves across k_min..k_max.
    """
    features = features or CLUSTER_FEATURES
    X = df[features].copy().fillna(0).values

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    k_max = min(k_max, len(df) - 1)
    k_range = list(range(k_min, k_max + 1))
    
    inertias = []
    silhouette_scores = []

    for k in k_range:
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=15)
        labels = kmeans.fit_predict(X_scaled)
        inertias.append(float(kmeans.inertia_))
        score = float(silhouette_score(X_scaled, labels))
        silhouette_scores.append(round(score, 4))

    best_k = k_range[int(np.argmax(silhouette_scores))]

    return {
        "k_range": k_range,
        "inertias": [round(x, 2) for x in inertias],
        "silhouette_scores": silhouette_scores,
        "recommended_k": best_k
    }

def label_cluster_profile(mean_metrics: Dict[str, float]) -> str:
    """
    Descriptive label for a cluster profile based on fundamental metric means.
    """
    rev = mean_metrics.get("rev_growth", 0.0)
    net = mean_metrics.get("net_growth", 0.0)
    asset = mean_metrics.get("asset_growth", 0.0)
    equity = mean_metrics.get("equity_growth", 0.0)

    if rev > 12.0 and net > 12.0:
        return "Aggressive High-Growth Expansion"
    elif rev > 5.0 and net > 5.0:
        return "Steady Compounder & Value Creator"
    elif asset > 10.0 and equity > 10.0 and net < 5.0:
        return "Capital & Asset Accumulator"
    elif rev < 0.0 or net < 0.0:
        return "Underperforming / Distressed"
    else:
        return "Mature / Defensive Low-Growth"

def run_kmeans_clustering(
    df: pd.DataFrame,
    n_clusters: int = 3,
    features: Optional[List[str]] = None
) -> Dict[str, Any]:
    """
    Executes K-Means clustering, PCA 2D/3D projections, and maps cohorts into
    the Three-Tier Investment Classification:
    - Tier 1: Recommended Buy / Top Performers
    - Tier 2: Stagnant Hold / Defensive
    - Tier 3: Underperforming / Avoid
    """
    features = features or CLUSTER_FEATURES
    clean_df = df.copy().reset_index(drop=True)
    if "company" in clean_df.columns and "name" not in clean_df.columns:
        clean_df["name"] = clean_df["company"]
    elif "name" in clean_df.columns and "company" not in clean_df.columns:
        clean_df["company"] = clean_df["name"]

    X = clean_df[features].fillna(0).values

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=20)
    cluster_labels = kmeans.fit_predict(X_scaled)
    clean_df["cluster"] = cluster_labels

    sil_score = float(silhouette_score(X_scaled, cluster_labels))
    sample_sil_values = silhouette_samples(X_scaled, cluster_labels)
    clean_df["silhouette"] = [round(float(s), 4) for s in sample_sil_values]

    # PCA 2D coordinates
    pca_2d = PCA(n_components=2, random_state=42)
    coords_2d = pca_2d.fit_transform(X_scaled)
    clean_df["pca_x"] = [round(float(x), 4) for x in coords_2d[:, 0]]
    clean_df["pca_y"] = [round(float(y), 4) for y in coords_2d[:, 1]]

    # PCA 3D coordinates
    pca_3d = PCA(n_components=3, random_state=42)
    coords_3d = pca_3d.fit_transform(X_scaled)
    clean_df["pca_z"] = [round(float(z), 2) for z in coords_3d[:, 2]]

    # Clean for JSON serialization (handle NaN/Inf in numeric columns)
    numeric_cols = clean_df.select_dtypes(include=[np.number]).columns
    clean_df[numeric_cols] = clean_df[numeric_cols].replace([np.inf, -np.inf], np.nan).fillna(0.0)

    explained_var_2d = [round(float(v) * 100, 2) for v in pca_2d.explained_variance_ratio_]
    explained_var_3d = [round(float(v) * 100, 2) for v in pca_3d.explained_variance_ratio_]

    # Compute mean metrics per cluster and assign 3-Tier classification
    cluster_stats = []
    for c_id in range(n_clusters):
        c_stocks = clean_df[clean_df["cluster"] == c_id]
        if len(c_stocks) == 0:
            continue
        
        means = {f: round(float(c_stocks[f].mean()), 2) for f in features}
        if "roa" in c_stocks.columns:
            means["roa"] = round(float(c_stocks["roa"].mean()), 2)
        if "roe" in c_stocks.columns:
            means["roe"] = round(float(c_stocks["roe"].mean()), 2)
        if "der" in c_stocks.columns:
            means["der"] = round(float(c_stocks["der"].mean()), 2)

        # Performance score for sorting tiers
        perf_score = (
            means.get("rev_growth", 0.0) * 0.35 +
            means.get("net_growth", 0.0) * 0.45 +
            (means.get("roe", 10.0) - 10.0) * 0.20
        )
        cluster_stats.append({
            "cluster_id": c_id,
            "means": means,
            "count": len(c_stocks),
            "perf_score": perf_score
        })

    # Sort clusters descending by performance to map directly to Tier 1, 2, 3
    cluster_stats.sort(key=lambda x: x["perf_score"], reverse=True)
    cluster_to_tier = {}
    for rank_idx, stat in enumerate(cluster_stats):
        tier_num = min(3, max(1, rank_idx + 1))
        cluster_to_tier[stat["cluster_id"]] = tier_num

    # Assign tier columns to clean_df
    clean_df["tier"] = clean_df["cluster"].map(lambda c: cluster_to_tier.get(c, 2))
    clean_df["tier_label"] = clean_df["tier"].map(lambda t: TIER_DEFINITIONS[t]["label"])
    clean_df["tier_desc"] = clean_df["tier"].map(lambda t: TIER_DEFINITIONS[t]["description"])
    clean_df["tier_name"] = clean_df["tier"].map(lambda t: TIER_DEFINITIONS[t]["name"])
    clean_df["recommendation"] = clean_df["tier"].map(lambda t: TIER_DEFINITIONS[t]["recommendation"])

    # Build cluster profiles
    cluster_profiles = []
    for stat in cluster_stats:
        c_id = stat["cluster_id"]
        c_stocks = clean_df[clean_df["cluster"] == c_id]
        means = stat["means"]
        tier_num = cluster_to_tier[c_id]
        tier_info = TIER_DEFINITIONS[tier_num]
        label = label_cluster_profile(means)
        
        cluster_profiles.append({
            "cluster_id": c_id,
            "tier": tier_num,
            "tier_label": tier_info["label"],
            "tier_description": tier_info["description"],
            "label": label,
            "count": len(c_stocks),
            "tickers": c_stocks["ticker"].tolist(),
            "mean_metrics": means,
            "avg_silhouette": round(float(c_stocks["silhouette"].mean()), 4)
        })

    # Sort profiles by tier (Tier 1 first)
    cluster_profiles.sort(key=lambda x: x["tier"])

    loadings_2d = {
        features[i]: {
            "PC1": round(float(pca_2d.components_[0, i]), 4),
            "PC2": round(float(pca_2d.components_[1, i]), 4)
        }
        for i in range(len(features))
    }

    return {
        "n_clusters": n_clusters,
        "overall_silhouette": round(sil_score, 4),
        "explained_variance_2d_percent": explained_var_2d,
        "explained_variance_3d_percent": explained_var_3d,
        "cluster_profiles": cluster_profiles,
        "pca_loadings": loadings_2d,
        "clustered_stocks": clean_df.to_dict(orient="records"),
        "tier_summary": {
            t: {
                "tier": t,
                "label": TIER_DEFINITIONS[t]["label"],
                "description": TIER_DEFINITIONS[t]["description"],
                "count": int((clean_df["tier"] == t).sum()),
                "tickers": clean_df[clean_df["tier"] == t]["ticker"].tolist()
            }
            for t in [1, 2, 3]
        }
    }
