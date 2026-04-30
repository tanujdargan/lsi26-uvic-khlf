"""Content clustering on the real 2,671 page titles.

Pipeline:
    1. Load page_views from full_data.csv
    2. Clean: drop paginated, login, search-result, junk titles
    3. Canonicalize (strip '- Upopolis' suffix)
    4. TF-IDF vectorize with bigram features
    5. KMeans with k chosen by silhouette score (try k=6..15)
    6. Label each cluster by top TF-IDF terms + top-view members
    7. Save vectorizer + kmeans + cluster labels
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import silhouette_score

from upopolis.io import parse_ga4_export

ARTIFACTS = Path("ml/artifacts")
MODEL_DIR = ARTIFACTS / "content_models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)


UPOPOLIS_SUFFIX = re.compile(r"\s*[-–]\s*Upopolis(?:\s*Island)?\s*$", re.IGNORECASE)
PAGINATION_RE = re.compile(r"\bPage\s+\d+(?:\s+of\s+\d+)?\b", re.IGNORECASE)
NOISE_RES = [
    re.compile(r"^You searched for", re.IGNORECASE),
    re.compile(r"^Login", re.IGNORECASE),
    re.compile(r"^Logging out", re.IGNORECASE),
    re.compile(r"fghfghfg", re.IGNORECASE),
    re.compile(r"^test\b", re.IGNORECASE),
    re.compile(r"^second document", re.IGNORECASE),
    re.compile(r"^\.", re.IGNORECASE),
]


def canonicalize(title: str) -> str:
    if not isinstance(title, str):
        return ""
    t = UPOPOLIS_SUFFIX.sub("", title).strip()
    t = PAGINATION_RE.sub("", t).strip()
    t = re.sub(r"\s+", " ", t)
    return t.rstrip(" -–")


def is_noise(title: str) -> bool:
    if not isinstance(title, str):
        return True
    return bool(PAGINATION_RE.search(title) or any(r.search(title) for r in NOISE_RES))


def pick_best_k(X, k_range=(5, 16)) -> tuple[int, dict]:
    """Choose k via silhouette score (higher is better)."""
    scores = {}
    for k in range(k_range[0], k_range[1]):
        km = KMeans(n_clusters=k, n_init=10, random_state=42)
        labels = km.fit_predict(X)
        # silhouette can be slow — subsample to 800 pts for speed
        sample_idx = np.random.default_rng(0).choice(
            X.shape[0], size=min(800, X.shape[0]), replace=False
        )
        sub_labels = labels[sample_idx]
        if len(np.unique(sub_labels)) >= 2:
            score = silhouette_score(X[sample_idx], sub_labels)
        else:
            score = -1
        scores[k] = round(float(score), 4)
    best_k = max(scores, key=scores.get)
    return best_k, scores


def main() -> None:
    bundle = parse_ga4_export(Path("data/full_data.csv"))
    pv = bundle.page_views.copy()
    pv.columns = ["title", "views"]
    print(f"loaded {len(pv)} page titles, total views {pv['views'].sum()}")

    # Clean
    pv["noise"] = pv["title"].map(is_noise)
    pv["canonical"] = pv["title"].map(canonicalize)
    clean = pv[~pv["noise"] & (pv["canonical"].str.len() > 1)].copy()
    print(f"  after cleanup: {len(clean)} pages, {clean['views'].sum()} views")

    # Aggregate duplicates
    agg = clean.groupby("canonical", as_index=False)["views"].sum()

    # TF-IDF
    vect = TfidfVectorizer(
        stop_words="english",
        ngram_range=(1, 2),
        min_df=3,
        max_df=0.5,
        max_features=5000,
    )
    X = vect.fit_transform(agg["canonical"].tolist())
    print(f"  TF-IDF matrix: {X.shape[0]} pages x {X.shape[1]} features")

    # Pick k
    print("picking k via silhouette score...")
    best_k, scores = pick_best_k(X, k_range=(5, 14))
    print(f"  silhouette scores: {scores}")
    print(f"  best k: {best_k}")

    # Final KMeans
    km = KMeans(n_clusters=best_k, n_init=20, random_state=42)
    labels = km.fit_predict(X)
    agg["cluster"] = labels

    # Label clusters by top TF-IDF terms + top-view members
    terms = np.array(vect.get_feature_names_out())
    clusters_out = []
    for c in range(best_k):
        centroid = km.cluster_centers_[c]
        top_term_idx = centroid.argsort()[::-1][:6]
        top_terms = [terms[i] for i in top_term_idx if centroid[i] > 0]
        members = agg[agg["cluster"] == c]
        top_pages = members.nlargest(6, "views")[["canonical", "views"]].to_dict("records")
        clusters_out.append({
            "cluster_id": int(c),
            "name": " / ".join(top_terms[:3]) if top_terms else f"cluster_{c}",
            "n_pages": int(len(members)),
            "total_views": int(members["views"].sum()),
            "share_of_clean": round(float(members["views"].sum() / agg["views"].sum() if agg["views"].sum() else 0), 4),
            "top_terms": top_terms,
            "top_pages": top_pages,
        })

    clusters_out = sorted(clusters_out, key=lambda c: -c["total_views"])

    # Save
    joblib.dump(vect, MODEL_DIR / "tfidf.joblib")
    joblib.dump(km, MODEL_DIR / "kmeans.joblib")
    agg[["canonical", "views", "cluster"]].to_csv(
        ARTIFACTS / "content_clusters.csv", index=False
    )

    summary = {
        "n_pages_raw": int(len(pv)),
        "n_pages_clean": int(len(agg)),
        "total_views": int(agg["views"].sum()),
        "best_k": int(best_k),
        "silhouette_scores": scores,
        "model": "TF-IDF(1-2 grams) + KMeans",
        "clusters": clusters_out,
    }
    (ARTIFACTS / "content_summary.json").write_text(json.dumps(summary, indent=2))

    print()
    print("Cluster summary:")
    for c in clusters_out:
        print(f"  [{c['cluster_id']}] {c['name']:40s}  {c['n_pages']:4d} pages · {c['total_views']:5d} views · {c['share_of_clean']*100:.1f}%")
    print(f"\nmodels: {MODEL_DIR}/")


if __name__ == "__main__":
    main()
