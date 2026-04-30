"""Content-journey analysis on the page_views section of the GA4 snapshot.

The snapshot only has aggregate page-view counts, not transition data, so we
cannot build a true Markov chain. Instead we:

1. Clean the page catalogue (strip DQ-audit noise: junk titles, pagination
   scraper endpoints, search-result pages, login screens).
2. Canonicalize titles by stripping the ' - Upopolis' / ' - Upopolis Island'
   suffix and collapsing pagination variants ('Docs Archive - Page 5 of 18'
   → 'Docs Archive').
3. Build a TF-IDF representation of the canonical titles and cluster them
   with k-means into a content taxonomy.
4. Post-hoc-label each cluster by inspecting its top tokens and highest-view
   members.
5. Classify pages into structural buckets by pattern matching (private
   messaging, group activity, condition page, policy/admin, content, etc.).
6. Compute head/tail distribution, content-scope shares, and orphan detection.

Outputs:
    analysis/content_journeys/
        CONTENT_JOURNEYS.md
        charts/ (6 PNGs)
        cleaned_pages.csv
        taxonomy.json
"""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer

from upopolis import parse_ga4_export
from upopolis.plotting import UPOPOLIS_PALETTE, apply_style

HERE = Path(__file__).parent
CHARTS = HERE / "charts"
CHARTS.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Regex library for title classification
# ---------------------------------------------------------------------------
UPOPOLIS_SUFFIX = re.compile(r"\s*[-–]\s*Upopolis(?:\s*Island)?\s*$", re.IGNORECASE)
PAGINATION_RE = re.compile(r"\bPage\s+\d+(?:\s+of\s+\d+)?\b", re.IGNORECASE)
SEARCH_RE = re.compile(r"^You searched for\b", re.IGNORECASE)
LOGIN_RE = re.compile(r"\blogin\b", re.IGNORECASE)
JUNK_RE = re.compile(r"^(?:test\b|fghfghfg|second document|\.)", re.IGNORECASE)

# Structural classification patterns
CLASSIFIERS: list[tuple[str, re.Pattern]] = [
    ("private_messages", re.compile(r"^Messages\b", re.IGNORECASE)),
    ("group_activity", re.compile(r"^(?:Groups|Friends & Groups)\b", re.IGNORECASE)),
    ("user_profile", re.compile(r"Author at Upopolis", re.IGNORECASE)),
    ("docs_archive", re.compile(r"^Docs Archive\b", re.IGNORECASE)),
    ("webinars", re.compile(r"Webinar", re.IGNORECASE)),
    ("admin_policy", re.compile(r"Privacy policy|Terms|Contact us|About", re.IGNORECASE)),
    ("login", re.compile(r"^Login", re.IGNORECASE)),
    ("home", re.compile(r"^Home\b", re.IGNORECASE)),
    ("search_result", re.compile(r"^You searched for", re.IGNORECASE)),
    (
        "medical_content",
        re.compile(
            r"\b(Diabetes|Anaesthesia|Cancer|Asthma|Leukemia|Arthritis|Autism|Epilepsy|Anxiety|Depression|ADHD|Cystic Fibrosis|Sickle Cell|Heart|Kidney|Liver|Crohn|Fibromyalgia)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "coping_content",
        re.compile(
            r"\b(coping|grief|tough times|parent|cope|loss|death|anxiety|stress|mental health|burnout)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "professional_content",
        re.compile(
            r"\b(Child Life Specialist|Professional|Collateral|Training|Resource)\b",
            re.IGNORECASE,
        ),
    ),
    ("blog_news", re.compile(r"\b(Blog|News|Events)\b", re.IGNORECASE)),
]


def canonicalize(title: str) -> str:
    """Strip '- Upopolis' suffix and collapse pagination variants."""

    if not isinstance(title, str):
        return ""
    t = UPOPOLIS_SUFFIX.sub("", title).strip()
    t = PAGINATION_RE.sub("", t).strip()
    t = re.sub(r"\s+", " ", t)
    return t.rstrip(" -–")


def classify_structure(title: str) -> str:
    for label, rx in CLASSIFIERS:
        if rx.search(title):
            return label
    return "other"


def scope_from_title(title: str) -> str:
    if re.search(r"Upopolis Island", title, re.IGNORECASE):
        return "island"
    if re.search(r"Upopolis", title, re.IGNORECASE):
        return "main"
    return "unknown"


def is_noise(title: str) -> bool:
    return bool(
        JUNK_RE.search(title)
        or SEARCH_RE.search(title)
        or PAGINATION_RE.search(title)
        or LOGIN_RE.search(title)
    )


def main() -> None:
    apply_style()
    bundle = parse_ga4_export()
    pv = bundle.page_views.copy()
    pv.columns = ["title", "views"]

    # ------------------------------------------------------------------
    # Clean + annotate
    # ------------------------------------------------------------------
    pv["scope"] = pv["title"].map(scope_from_title)
    pv["canonical"] = pv["title"].map(canonicalize)
    pv["noise"] = pv["title"].map(is_noise)
    pv["structure"] = pv["title"].map(classify_structure)

    clean = pv[~pv["noise"]].copy()
    clean_noise_views = pv[pv["noise"]]["views"].sum()
    total_views = pv["views"].sum()
    clean_views = clean["views"].sum()

    clean.to_csv(HERE / "cleaned_pages.csv", index=False)

    # ------------------------------------------------------------------
    # Structural distribution
    # ------------------------------------------------------------------
    struct_totals = (
        clean.groupby("structure")["views"]
        .agg(["sum", "count"])
        .rename(columns={"sum": "views", "count": "pages"})
        .sort_values("views", ascending=False)
    )
    struct_totals["share"] = struct_totals["views"] / struct_totals["views"].sum()

    fig, ax = plt.subplots(figsize=(11, 6))
    colors_struct = [UPOPOLIS_PALETTE["terra"]] * len(struct_totals)
    ax.barh(struct_totals.index[::-1], struct_totals["views"][::-1], color=colors_struct)
    for i, (idx, row) in enumerate(struct_totals[::-1].iterrows()):
        ax.text(
            row["views"] + 8,
            i,
            f"{int(row['views'])} views · {row['pages']} pages · {row['share']*100:.1f}%",
            va="center",
            fontsize=9,
        )
    ax.set_title("Content structure shares (after DQ cleanup)")
    ax.set_xlabel("Views (28-day window)")
    ax.set_xlim(0, struct_totals["views"].max() * 1.5)
    fig.tight_layout()
    fig.savefig(CHARTS / "01_structure_shares.png")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Head/tail distribution — long tail check
    # ------------------------------------------------------------------
    sorted_views = clean["views"].sort_values(ascending=False).reset_index(drop=True)
    cum = sorted_views.cumsum() / sorted_views.sum()
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.plot(np.arange(len(cum)) + 1, cum.values * 100, color=UPOPOLIS_PALETTE["terra"], linewidth=2)
    ax.set_xscale("log")
    # Mark 50% and 80% cumulative thresholds
    for pct, color in [(0.5, UPOPOLIS_PALETTE["warn"]), (0.8, UPOPOLIS_PALETTE["bad"])]:
        n_pages = int((cum < pct).sum()) + 1
        ax.axhline(pct * 100, color=color, linestyle="--", linewidth=1, alpha=0.7)
        ax.text(
            n_pages,
            pct * 100 + 2,
            f"{int(pct*100)}% of views in top {n_pages} pages",
            color=color,
            fontsize=9,
        )
    ax.set_title("Cumulative view share across pages (log scale)")
    ax.set_xlabel("Page rank (log scale)")
    ax.set_ylabel("Cumulative % of views")
    ax.set_ylim(0, 105)
    fig.tight_layout()
    fig.savefig(CHARTS / "02_head_tail_curve.png")
    plt.close(fig)

    head_pages = int((cum < 0.5).sum()) + 1
    long_tail_ratio = float((clean["views"] == 1).sum()) / len(clean)

    # ------------------------------------------------------------------
    # Main vs Island scope
    # ------------------------------------------------------------------
    scope_totals = (
        clean.groupby("scope")["views"]
        .agg(["sum", "count"])
        .rename(columns={"sum": "views", "count": "pages"})
    )
    scope_totals["share"] = scope_totals["views"] / scope_totals["views"].sum()

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(
        scope_totals.index,
        scope_totals["views"],
        color=[UPOPOLIS_PALETTE["terra"], UPOPOLIS_PALETTE["info"], UPOPOLIS_PALETTE["grey"]],
    )
    for i, (label, row) in enumerate(scope_totals.iterrows()):
        ax.text(
            i,
            row["views"] + 20,
            f"{int(row['views'])} ({row['share']*100:.1f}%)\n{int(row['pages'])} pages",
            ha="center",
            fontsize=10,
        )
    ax.set_title("Upopolis main vs Upopolis Island scope")
    ax.set_ylabel("Views")
    fig.tight_layout()
    fig.savefig(CHARTS / "03_scope_split.png")
    plt.close(fig)

    # ------------------------------------------------------------------
    # TF-IDF + KMeans semantic clustering on canonical titles
    # ------------------------------------------------------------------
    # Use canonical titles as docs; weight each doc by its views so that popular
    # pages pull clusters toward them.
    # Aggregate duplicates created by canonicalization.
    agg = clean.groupby("canonical", as_index=False)["views"].sum()
    agg = agg[agg["canonical"].str.len() > 1]
    docs = agg["canonical"].tolist()

    vect = TfidfVectorizer(
        stop_words="english",
        ngram_range=(1, 2),
        min_df=2,
        max_df=0.5,
    )
    X = vect.fit_transform(docs)

    k = 8
    km = KMeans(n_clusters=k, n_init=10, random_state=42)
    labels = km.fit_predict(X)
    agg["cluster"] = labels

    # Name each cluster by its top 3 TF-IDF terms (on the centroid)
    terms = np.array(vect.get_feature_names_out())
    cluster_names: dict[int, str] = {}
    cluster_top_pages: dict[int, list[str]] = {}
    cluster_rows = []
    for c in range(k):
        centroid = km.cluster_centers_[c]
        top_idx = centroid.argsort()[::-1][:4]
        top_terms = [terms[i] for i in top_idx if centroid[i] > 0]
        cname = " / ".join(top_terms[:3]) if top_terms else f"cluster_{c}"
        cluster_names[c] = cname
        members = agg[agg["cluster"] == c]
        top_pages = members.nlargest(5, "views")["canonical"].tolist()
        cluster_top_pages[c] = top_pages
        cluster_rows.append(
            {
                "cluster_id": c,
                "name": cname,
                "n_pages": int(len(members)),
                "total_views": int(members["views"].sum()),
                "share_of_clean": float(members["views"].sum() / agg["views"].sum()),
                "top_pages": top_pages,
            }
        )
    cluster_df = pd.DataFrame(cluster_rows).sort_values("total_views", ascending=False)

    fig, ax = plt.subplots(figsize=(12, 6))
    sizes = cluster_df["total_views"]
    ax.barh(
        [f"[{r.cluster_id}] {r['name']}" for _, r in cluster_df[::-1].iterrows()],
        sizes[::-1],
        color=UPOPOLIS_PALETTE["terra"],
    )
    for i, (_, r) in enumerate(cluster_df[::-1].iterrows()):
        ax.text(
            r["total_views"] + 10,
            i,
            f"{r['n_pages']} pages · {r['share_of_clean']*100:.1f}%",
            va="center",
            fontsize=9,
        )
    ax.set_title(f"TF-IDF k-means content clusters (k={k})")
    ax.set_xlabel("Total views")
    ax.set_xlim(0, cluster_df["total_views"].max() * 1.35)
    fig.tight_layout()
    fig.savefig(CHARTS / "04_semantic_clusters.png")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Orphans: pages with exactly 1 view in the window
    # ------------------------------------------------------------------
    orphans = clean[clean["views"] == 1]
    n_orphans = int(len(orphans))

    fig, ax = plt.subplots(figsize=(9, 5))
    bins = [1, 2, 3, 5, 10, 25, 100, 1000]
    hist, edges = np.histogram(clean["views"], bins=bins)
    labels_h = [f"{edges[i]}–{edges[i+1]-1}" for i in range(len(edges) - 1)]
    colors = [
        UPOPOLIS_PALETTE["grey"] if b[0] <= 2
        else UPOPOLIS_PALETTE["warn"] if b[0] < 10
        else UPOPOLIS_PALETTE["terra"]
        for b in zip(edges[:-1], edges[1:])
    ]
    ax.bar(labels_h, hist, color=colors)
    for i, v in enumerate(hist):
        ax.text(i, v + 1, str(int(v)), ha="center", fontsize=10)
    ax.set_title("Page popularity distribution (views per page, log-like bins)")
    ax.set_xlabel("Views bucket")
    ax.set_ylabel("Number of pages")
    fig.tight_layout()
    fig.savefig(CHARTS / "05_page_popularity_histogram.png")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Top pages table as a chart
    # ------------------------------------------------------------------
    top20 = clean.nlargest(20, "views").copy()
    fig, ax = plt.subplots(figsize=(12, 8))
    titles = top20["canonical"].str.slice(0, 55)
    colors_top = [
        UPOPOLIS_PALETTE["bad"] if s == "private_messages" or s == "group_activity"
        else UPOPOLIS_PALETTE["warn"] if s == "home" or s == "login"
        else UPOPOLIS_PALETTE["terra"]
        for s in top20["structure"]
    ]
    ax.barh(titles[::-1], top20["views"][::-1], color=colors_top[::-1])
    for i, (_, r) in enumerate(top20[::-1].iterrows()):
        ax.text(
            r["views"] + 4,
            i,
            f"{r['views']}  [{r['structure']}]",
            va="center",
            fontsize=8,
        )
    ax.set_title("Top 20 cleaned pages (red = private/PII-leaky, gold = admin, orange = content)")
    ax.set_xlabel("Views")
    ax.set_xlim(0, top20["views"].max() * 1.4)
    fig.tight_layout()
    fig.savefig(CHARTS / "06_top_pages.png")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Build a pseudo-graph: edges inferred from title co-tokens
    # (since we don't have real transition data)
    # Nodes = canonical pages, edges weighted by shared informative tokens.
    # Compute PageRank as a weak "content influence" signal.
    # ------------------------------------------------------------------
    import networkx as nx

    top_for_graph = agg.nlargest(100, "views").reset_index(drop=True)
    G = nx.Graph()
    token_sets = []
    for _, r in top_for_graph.iterrows():
        toks = set(
            re.findall(r"[a-z0-9]{4,}", r["canonical"].lower())
        ) - {"upopolis", "island", "page"}
        token_sets.append(toks)
        G.add_node(
            r["canonical"],
            views=int(r["views"]),
            structure=classify_structure(r["canonical"]),
        )
    for i in range(len(top_for_graph)):
        for j in range(i + 1, len(top_for_graph)):
            shared = len(token_sets[i] & token_sets[j])
            if shared >= 2:
                G.add_edge(
                    top_for_graph.loc[i, "canonical"],
                    top_for_graph.loc[j, "canonical"],
                    weight=shared,
                )
    pr = nx.pagerank(G, weight="weight")
    pr_df = pd.DataFrame(
        sorted(pr.items(), key=lambda x: -x[1])[:20],
        columns=["page", "pagerank"],
    )
    pr_df = pr_df.merge(
        top_for_graph[["canonical", "views"]], left_on="page", right_on="canonical"
    ).drop(columns="canonical")

    # ------------------------------------------------------------------
    # Write report
    # ------------------------------------------------------------------
    taxonomy = {
        "total_pages": int(len(pv)),
        "total_views": int(total_views),
        "clean_pages": int(len(clean)),
        "clean_views": int(clean_views),
        "noise_views": int(clean_noise_views),
        "noise_view_share": round(clean_noise_views / total_views, 4) if total_views else 0,
        "n_clusters": k,
        "clusters": [
            {
                "id": int(r["cluster_id"]),
                "name": r["name"],
                "n_pages": int(r["n_pages"]),
                "total_views": int(r["total_views"]),
                "share": round(float(r["share_of_clean"]), 4),
                "top_pages": r["top_pages"],
            }
            for _, r in cluster_df.iterrows()
        ],
        "structure_distribution": {
            idx: {
                "views": int(row["views"]),
                "pages": int(row["pages"]),
                "share": round(float(row["share"]), 4),
            }
            for idx, row in struct_totals.iterrows()
        },
        "scope_distribution": {
            idx: {
                "views": int(row["views"]),
                "pages": int(row["pages"]),
                "share": round(float(row["share"]), 4),
            }
            for idx, row in scope_totals.iterrows()
        },
        "head_pages_for_50pct": int(head_pages),
        "long_tail_single_view_ratio": round(long_tail_ratio, 4),
        "pagerank_top20": [
            {"page": row["page"], "views": int(row["views"]), "pagerank": round(float(row["pagerank"]), 5)}
            for _, row in pr_df.iterrows()
        ],
    }
    (HERE / "taxonomy.json").write_text(json.dumps(taxonomy, indent=2))

    print("content-journeys analysis complete")
    print(f"  total pages: {len(pv)}  total views: {total_views}")
    print(f"  clean pages: {len(clean)}  clean views: {clean_views}")
    print(f"  noise (DQ-excluded) views: {clean_noise_views} ({clean_noise_views/total_views:.1%})")
    print(f"  head pages for 50% of views: {head_pages}")
    print(f"  single-view (orphan) ratio: {long_tail_ratio:.1%}")
    print()
    print("structural distribution:")
    print(struct_totals.round(3))
    print()
    print("tfidf+kmeans clusters:")
    print(cluster_df.drop(columns="top_pages").to_string(index=False))
    print()
    print("top pagerank pages:")
    print(pr_df.to_string(index=False))


if __name__ == "__main__":
    main()
