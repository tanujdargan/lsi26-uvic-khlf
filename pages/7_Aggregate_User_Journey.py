"""Aggregate User Journey Map — port of `notebooks/aggregate_user_journey_umap.ipynb`.

Follows the notebook's 13-step sequence so stakeholders can see the
complete analysis process: data loading → canonicalization → role tagging →
stage classification → ideal journey definitions → embedding → content map →
stage metrics → ideal journey comparison → findings → limitations.
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from upopolis.dashboard_charts import (
    aggregate_journey_scatter,
    ideal_journey_overview_chart,
    ideal_journey_stage_chart,
    journey_stage_bar,
)
from upopolis.dashboard_data import (
    load_aggregate_journey_umap,
    load_aggregate_user_journey_summary,
    load_ideal_journey_summary,
    load_journey_stage_summary,
)
from upopolis.dashboard_ui import (
    callout,
    configure_page,
    metric_row,
    page_header,
    section_header,
)

configure_page("Aggregate User Journey Map")
page_header(
    "Aggregate User Journey Map",
    "A content-level journey map built from aggregate GA4 page views. "
    "It shows how Upopolis content is organized and where ideal journeys "
    "may be supported or under-discovered.",
)

callout(
    "<strong>Important framing.</strong> This is not session-level journey "
    "tracking. It does not show the exact path any one user took. It uses "
    "page titles, page categories, and aggregate views to map the content "
    "ecosystem.",
    kind="warn",
)

# ---------------------------------------------------------------------------
# Load data
# ---------------------------------------------------------------------------

umap_df = load_aggregate_journey_umap()
stage_df = load_journey_stage_summary()
ideal_df = load_ideal_journey_summary()
summary = load_aggregate_user_journey_summary()

if umap_df is None or stage_df is None or ideal_df is None:
    callout(
        "Aggregate user journey outputs were not found. Run "
        "<code>notebooks/aggregate_user_journey_umap.ipynb</code> first "
        "to generate the required files under "
        "<code>analysis/aggregate_user_journey/</code>.",
        kind="danger",
    )
    st.stop()

# ---------------------------------------------------------------------------
# Derived values shared across tabs
# ---------------------------------------------------------------------------

total_pages = len(umap_df)
total_views = int(umap_df["views"].sum())

_mission_stages = {
    "Medical Information",
    "Coping / Emotional Support",
    "Peer / Community Support",
    "Program / Event",
}
_admin_stages = {"Admin / Noise", "Unclassified"}

mission_views = int(umap_df[umap_df["journey_stage"].isin(_mission_stages)]["views"].sum())
admin_views = int(umap_df[umap_df["journey_stage"].isin(_admin_stages)]["views"].sum())
mission_share = mission_views / total_views if total_views else 0.0
admin_share = admin_views / total_views if total_views else 0.0
orphan_total = int(stage_df["orphan_pages"].sum()) if "orphan_pages" in stage_df.columns else None

embedding_method = (summary.get("embedding_method", "UMAP") if summary else "UMAP")

# Reporting window
rw = summary.get("reporting_window", {}) if summary else {}
ds = summary.get("data_scale", {}) if summary else {}

# Role summary from the umap_df page_role column
if "page_role" in umap_df.columns:
    role_summary = (
        umap_df.groupby("page_role")
        .agg(pages=("canonical_title", "count"), views=("views", "sum"))
        .reset_index()
        .sort_values("views", ascending=False)
    )
    role_summary["view_share"] = (
        role_summary["views"] / role_summary["views"].sum() * 100
    ).round(1)
else:
    role_summary = None

# Top 10 pages
top10_pages = umap_df.nlargest(10, "views")[
    ["canonical_title", "views", "journey_stage", "scope"]
].reset_index(drop=True)

# Ideal journey definitions from summary JSON
ideal_journeys_def: dict[str, list[str]] = {}
if summary and "ideal_journeys" in summary:
    for j in summary["ideal_journeys"]:
        ideal_journeys_def[j["journey"]] = j["stages"]

# ---------------------------------------------------------------------------
# Tabs  — follow notebook step order
# ---------------------------------------------------------------------------

tabs = st.tabs([
    "Overview",
    "Content Map",
    "Page Roles",
    "Journey Stages",
    "Ideal Journeys",
    "Content Gaps",
    "Limitations",
])

# ==========================================================================
# Tab 1 — Overview  (replaces notebook intro + Step 11 findings)
# ==========================================================================
with tabs[0]:
    section_header(
        "What this analysis shows",
        "A plain-English summary of the process and key findings.",
    )

    st.markdown(
        "This analysis takes every page on Upopolis and builds a "
        "**content map** — a picture of what kinds of content exist and "
        "how much attention each kind received.\n\n"
        "**What we can show:**\n"
        "- Which kinds of content exist on the platform.\n"
        "- Which kinds of content received the most attention overall.\n"
        "- Whether mission-critical stages (medical, coping, peer support, "
        "programs) are well-attended or under-discovered.\n\n"
        "**What we cannot show:**\n"
        "- The exact path any individual user took.\n"
        "- Whether someone who landed on a medical page later reached a "
        "peer support page — we have no transition data from this export.\n"
        "- Personal identifiers, demographics, or clinical outcomes."
    )

    st.markdown(
        f"**Reporting window:** {rw.get('start', '?')} → "
        f"{rw.get('end', '?')} ({rw.get('days', '?')} days)  \n"
        f"**Raw pages parsed:** {ds.get('raw_pages', total_pages):,}  \n"
        f"**Canonical pages after deduplication:** "
        f"{ds.get('canonical_pages', total_pages):,}  \n"
        f"**Embedding method:** {embedding_method}"
    )

    metric_row([
        ("Mapped pages", f"{total_pages:,}", None),
        ("Total views", f"{total_views:,}", None),
        ("Mission-aligned view share",
         f"{mission_share * 100:.1f}%",
         f"{mission_views:,} views on program content"),
        ("Admin / noise view share",
         f"{admin_share * 100:.1f}%",
         f"{admin_views:,} views on admin or unclassified pages"),
    ])

    # --- Auto-generated findings (Step 11 logic) ---
    section_header("Key findings")

    top_stage_row = stage_df.sort_values("total_views", ascending=False).iloc[0]
    top_stage_name = top_stage_row["journey_stage"]
    top_stage_share = float(top_stage_row["pct_views"])

    weak_stages = (
        ideal_df[ideal_df["attention_flag"].isin(["Needs review", "Low attention"])]
        .groupby("stage")["ideal_journey"]
        .apply(lambda s: sorted(set(s)))
        .to_dict()
    )

    mission_msg = (
        f"Mission-aligned content (Medical Information, Coping, Peer Support, "
        f"Program/Event) accounts for **{mission_share * 100:.1f}%** of attention."
    )
    if mission_share >= 0.5:
        mission_msg += (
            " That is a healthy majority — most attention is reaching "
            "content the program cares about."
        )
    elif mission_share >= 0.3:
        mission_msg += (
            " That is a meaningful share but leaves room to drive more "
            "discovery into these areas."
        )
    else:
        mission_msg += (
            " That is a small share — most attention is going to entry, "
            "account, or admin pages instead of mission-critical content."
        )

    st.markdown(
        f"- The most-viewed journey stage is **{top_stage_name}**, taking "
        f"**{top_stage_share * 100:.1f}%** of all views in this window.\n"
        f"- {mission_msg}\n"
        f"- Admin / Noise pages account for **{admin_share * 100:.1f}%** of views. "
        "High admin traffic can make mission-aligned pages harder to surface "
        "in analytics and navigation."
    )

    if weak_stages:
        weak_bits = "; ".join(
            f"**{stage}** (low or needs review in "
            f"{len(journeys_)} ideal journey{'s' if len(journeys_) > 1 else ''})"
            for stage, journeys_ in weak_stages.items()
        )
        st.markdown(
            f"- Stages flagged as low or needs-review across ideal journeys: "
            f"{weak_bits}."
        )
    else:
        st.markdown(
            "- Every ideal journey stage received at least 'Some attention' — "
            "a positive aggregate signal."
        )

    if "scope" in umap_df.columns and (umap_df["scope"] == "island").any():
        island_views = int(umap_df.loc[umap_df["scope"] == "island", "views"].sum())
        island_share = island_views / total_views if total_views else 0.0
        if island_share >= 0.10:
            st.markdown(
                f"- Upopolis Island accounts for **{island_share * 100:.1f}%** "
                "of views and clusters as a distinct region of the content map, "
                "suggesting it functions as a parallel journey space."
            )
        else:
            st.markdown(
                f"- Upopolis Island accounts for **{island_share * 100:.1f}%** "
                "of views — currently a minor part of the aggregate journey."
            )

    callout(
        "These findings are auto-generated from the analysis outputs. "
        "Treat them as a starting point for conversation with the Upopolis "
        "team — programmatic context will always add nuance the rules "
        "cannot see.",
        kind="info",
    )

    # --- Top 10 pages (Step 9 output) ---
    section_header("Top 10 pages by view count")
    st.dataframe(
        top10_pages.rename(columns={
            "canonical_title": "Page title",
            "views": "Views",
            "journey_stage": "Journey stage",
            "scope": "Site scope",
        }),
        use_container_width=True,
        hide_index=True,
    )

# ==========================================================================
# Tab 2 — Content Map  (Step 8)
# ==========================================================================
with tabs[1]:
    section_header(
        "Content map",
        f"Every Upopolis page placed on a 2-D map using {embedding_method}. "
        "Pages close together have similar titles or roles. "
        "Bigger points received more views.",
    )

    callout(
        f"This map uses <strong>{embedding_method}</strong> to place pages "
        "in 2-D space. It is a <em>similarity map</em>, not a flowchart — "
        "proximity means similar content, not that users moved between those "
        "pages. Circles = Upopolis main site. Triangles = Upopolis Island.",
        kind="info",
    )

    col_f, col_s = st.columns(2)
    all_stages = sorted(umap_df["journey_stage"].dropna().unique().tolist())
    all_scopes = (
        sorted(umap_df["scope"].dropna().unique().tolist())
        if "scope" in umap_df.columns else []
    )
    with col_f:
        selected_stages = st.multiselect(
            "Filter by journey stage",
            options=all_stages,
            default=all_stages,
            key="map_stages",
        )
    with col_s:
        selected_scopes = st.multiselect(
            "Filter by site scope",
            options=all_scopes,
            default=all_scopes,
            key="map_scopes",
            help="Main = Upopolis main site. Island = Upopolis Island.",
        )
    top_n = st.slider(
        "Label top N pages by views",
        min_value=0, max_value=40, value=15, step=5,
        key="map_top_n",
    )

    st.plotly_chart(
        aggregate_journey_scatter(
            umap_df,
            stage_filter=selected_stages or None,
            scope_filter=selected_scopes or None,
            top_n_labels=top_n,
            title=f"Aggregate content map ({embedding_method})",
        ),
        width="stretch",
    )
    st.caption(
        "Pages close together have similar titles or roles. "
        "Bigger points received more views. "
        "Labels show the top pages by view count."
    )

# ==========================================================================
# Tab 3 — Page Roles  (Steps 2–3)
# ==========================================================================
with tabs[2]:
    section_header(
        "How pages are classified",
        "Steps 2–3 of the notebook: canonicalization and role tagging.",
    )

    st.markdown(
        "Before any journey analysis, each page goes through two cleaning steps:\n\n"
        "**Step 2 — Canonicalization.** GA4 records each page title exactly as "
        "the browser saw it, which means the same logical page often appears "
        "under several variants (e.g. `Home - Upopolis` and "
        "`Home - Upopolis Island`, or `Docs Archive - Page 5 of 18`). "
        "We strip site suffixes, drop pagination fragments, and sum the views "
        "of every variant that collapses to the same canonical title.\n\n"
        "**Step 3 — Role tagging.** Some pages are not destination content — "
        "they are login screens, 404 pages, search results, or junk titles. "
        "We tag each page's role transparently so nothing is silently deleted."
    )

    st.markdown("**Page roles assigned:**")
    role_table = pd.DataFrame([
        ("content", "Regular mission or program content — the main subject of analysis."),
        ("account", "Login, sign-in, register, password, and account management pages."),
        ("user_profile", "Author pages or member activity feeds."),
        ("noise_search", '"You searched for …" results pages.'),
        ("noise_not_found", "404 / page-not-found responses."),
        ("noise_private", "Private inbox or message URLs."),
        ("noise_junk", "Junk or staging titles (test, fghfghfg, …)."),
        ("noise_admin_policy", "Privacy Policy, Terms of Use, FAQ, Accessibility pages."),
    ], columns=["Role", "Meaning"])
    st.dataframe(role_table, use_container_width=True, hide_index=True)

    if role_summary is not None:
        section_header("Role breakdown for this dataset")
        st.dataframe(
            role_summary.rename(columns={
                "page_role": "Role",
                "pages": "Pages",
                "views": "Views",
                "view_share": "View share (%)",
            }),
            use_container_width=True,
            hide_index=True,
        )
        callout(
            "Noise roles are not deleted — they are preserved and tagged so "
            "the journey-stage analysis stays transparent. Pages tagged as "
            "noise or account will appear in the <strong>Admin / Noise</strong> "
            "or <strong>Account / Login</strong> journey stages.",
            kind="info",
        )

    metric_row([
        ("Raw pages parsed", f"{ds.get('raw_pages', '?'):,}", None),
        ("Canonical pages after deduplication",
         f"{ds.get('canonical_pages', total_pages):,}", None),
    ])

# ==========================================================================
# Tab 4 — Journey Stages  (Steps 4 + 9)
# ==========================================================================
with tabs[3]:
    section_header(
        "Journey stage classification",
        "Step 4: each page is tagged with the journey stage its title describes.",
    )

    st.markdown(
        "Each canonical page title is matched against a set of keyword rules "
        "to assign a journey stage. The rules run in priority order — "
        "more specific patterns take precedence over broader ones."
    )

    stage_rules = pd.DataFrame([
        ("Entry / Orientation",
         "Home, About, Welcome, Contact, Youth, Getting Started"),
        ("Account / Login",
         "Login, Sign in, Register, Password, Account, My Upopolis"),
        ("Browse / Directory",
         "Docs Archive, Blog, Resources, Library, Directory, Index"),
        ("Medical Information",
         "Diabetes, Cancer, Asthma, Leukemia, Arthritis, Cardiology, "
         "Epilepsy, Cystic Fibrosis, Surgery, Chronic illness …"),
        ("Coping / Emotional Support",
         "Coping, Grief, Tough times, Loss, Anxiety, Depression, "
         "Mental health, Parent is sick, Sibling is sick …"),
        ("Peer / Community Support",
         "Groups, Friends, Crew, Forum, Members, Community, "
         "Chat, Peer, Connect, UPal, Buddy …"),
        ("Program / Event",
         "Webinars, Upedia, ACL Buddies, Events, Workshops, "
         "Programs, Series, Episodes, Modules …"),
        ("Professional / Caregiver",
         "Child Life Specialist, Professional, Caregiver, Parent, "
         "Teacher, Educator, Family, Clinician, Referrer …"),
        ("Admin / Noise",
         "Pages tagged with a noise or account role in Step 3."),
        ("Unclassified",
         "Pages that did not match any rule above."),
    ], columns=["Journey stage", "Title keywords / rules"])
    st.dataframe(stage_rules, use_container_width=True, hide_index=True)

    callout(
        "These are rule-based labels. They are easy to inspect, easy to "
        "change, and they are not a machine-learning prediction.",
        kind="info",
    )

    section_header(
        "Stage metrics (Step 9)",
        "How many pages and views does each stage account for?",
    )

    st.plotly_chart(
        journey_stage_bar(stage_df, title="Page views by journey stage"),
        width="stretch",
    )

    display_cols = [
        "journey_stage", "n_pages", "total_views", "pct_views",
        "median_views_per_page", "orphan_pages",
    ]
    available_cols = [c for c in display_cols if c in stage_df.columns]
    table_df = stage_df[available_cols].copy().rename(columns={
        "journey_stage": "Journey stage",
        "n_pages": "Pages",
        "total_views": "Total views",
        "pct_views": "View share",
        "median_views_per_page": "Median views / page",
        "orphan_pages": "Orphan pages",
    })
    if "View share" in table_df.columns:
        table_df["View share"] = (
            table_df["View share"] * 100
        ).round(1).astype(str) + "%"

    st.dataframe(
        table_df.sort_values("Total views", ascending=False),
        use_container_width=True, hide_index=True,
    )

    st.markdown(
        "**Orphan pages** are pages that received exactly one view in the "
        "reporting window. A high orphan count in a mission-aligned stage "
        "suggests content that exists but is rarely discovered."
    )

    section_header("Top 10 pages by view count")
    st.dataframe(
        top10_pages.rename(columns={
            "canonical_title": "Page title",
            "views": "Views",
            "journey_stage": "Stage",
            "scope": "Site scope",
        }),
        use_container_width=True, hide_index=True,
    )

# ==========================================================================
# Tab 5 — Ideal Journeys  (Steps 5 + 10)
# ==========================================================================
with tabs[4]:
    section_header(
        "Ideal journey templates (Step 5)",
        "These are desired pathways, not observed user paths.",
    )

    callout(
        "Each journey below is a <strong>hypothetical pathway</strong> "
        "describing what a user type <em>might</em> need to do on Upopolis. "
        "The team designed these journeys based on program goals, not from "
        "observed click data.",
        kind="info",
    )

    # Journey definitions table
    if ideal_journeys_def:
        def_rows = [
            {
                "Journey": name,
                "Stage sequence": " → ".join(stages),
            }
            for name, stages in ideal_journeys_def.items()
        ]
        st.dataframe(
            pd.DataFrame(def_rows),
            use_container_width=True, hide_index=True,
        )
    else:
        st.markdown(
            "| Journey | Stage sequence |\n"
            "| --- | --- |\n"
            "| A. Newly Diagnosed Youth | Entry → Medical Info → Coping → Peer Support |\n"
            "| B. Youth Seeking Peer Support | Entry → Peer Support → Program/Event |\n"
            "| C. Sibling or Grief Support User | Entry → Coping → Peer Support |\n"
            "| D. Parent / Caregiver | Entry → Professional/Caregiver → Medical → Coping |\n"
            "| E. Professional / Referrer | Entry → Professional/Caregiver → Programs → Browse |"
        )

    section_header(
        "Ideal journeys vs aggregate attention (Step 10)",
        "How much attention does each stage receive across the ideal pathways?",
    )

    st.markdown(
        "For each ideal journey we walk through the stages in order and check "
        "how much aggregate attention that stage received in the data. "
        "The result is collapsed into a single flag:\n\n"
        "🟢 **Strong attention** — ≥ 20% of total views  \n"
        "🟡 **Some attention** — 10–20% of total views  \n"
        "🟠 **Low attention** — 3–10% of total views  \n"
        "🔴 **Needs review** — < 3% of views, or stage has no pages  \n"
        "\n*These thresholds are starting points for conversation, not "
        "statistical tests.*"
    )

    # Overview block chart (all journeys × all steps)
    st.plotly_chart(
        ideal_journey_overview_chart(
            ideal_df,
            title="Ideal journey stages — aggregate attention per step",
        ),
        width="stretch",
    )

    # Pivot table for at-a-glance reading
    section_header("Stage-by-step summary table")
    _attention_emoji = {
        "Strong attention": "🟢 Strong",
        "Some attention":   "🟡 Some",
        "Low attention":    "🟠 Low",
        "Needs review":     "🔴 Needs review",
    }
    pivot_df = (
        ideal_df
        .assign(
            cell=lambda d: d["stage"] + " (" + d["attention_flag"].map(
                lambda x: _attention_emoji.get(str(x), str(x))
            ) + ")"
        )
        .pivot(index="ideal_journey", columns="step_order", values="cell")
    )
    pivot_df.columns = [f"Step {c}" for c in pivot_df.columns]
    pivot_df.index.name = "Journey"
    st.dataframe(pivot_df, use_container_width=True)

    # Per-journey detail
    section_header("Per-journey detail")
    journeys_list = ideal_df["ideal_journey"].unique().tolist()
    journey_tabs = st.tabs(
        [j.split(". ", 1)[-1] if ". " in j else j for j in journeys_list]
    )
    for jt, journey_name in zip(journey_tabs, journeys_list):
        with jt:
            st.plotly_chart(
                ideal_journey_stage_chart(
                    ideal_df,
                    journey_name,
                    title=f"{journey_name} — stage view share",
                ),
                width="stretch",
            )
            j_df = ideal_df[ideal_df["ideal_journey"] == journey_name].copy()
            j_df = j_df.sort_values("step_order")
            j_df["attention_flag"] = j_df["attention_flag"].map(
                lambda x: _attention_emoji.get(str(x), str(x))
            )
            j_df["stage_views_share"] = (
                j_df["stage_views_share"] * 100
            ).round(1).astype(str) + "%"
            st.dataframe(
                j_df[["stage", "stage_pages", "stage_views",
                       "stage_views_share", "attention_flag"]].rename(columns={
                    "stage": "Stage",
                    "stage_pages": "Pages in stage",
                    "stage_views": "Views",
                    "stage_views_share": "View share",
                    "attention_flag": "Attention",
                }),
                use_container_width=True, hide_index=True,
            )

# ==========================================================================
# Tab 6 — Content Gaps
# ==========================================================================
with tabs[5]:
    section_header(
        "Content discovery gaps",
        "Where might users struggle to find mission-aligned content?",
    )
    callout(
        "These findings are based on aggregate page views only. "
        "They suggest <em>possible</em> gaps — not confirmed user problems. "
        "Use alongside program team knowledge for context.",
        kind="info",
    )

    section_header("Under-discovered mission-aligned pages")
    mission_umap = umap_df[umap_df["journey_stage"].isin(_mission_stages)].copy()
    orphan_cutoff = 5
    under_disc = (
        mission_umap[mission_umap["views"] <= orphan_cutoff]
        .sort_values("views")[["canonical_title", "journey_stage", "scope", "views"]]
        .head(30)
    )
    if not under_disc.empty:
        st.markdown(
            f"The following mission-aligned pages have **{orphan_cutoff} or fewer "
            "views**. They may be hard to find or not linked from main navigation."
        )
        st.dataframe(
            under_disc.rename(columns={
                "canonical_title": "Page title",
                "journey_stage": "Stage",
                "scope": "Site scope",
                "views": "Views",
            }),
            use_container_width=True, hide_index=True,
        )
    else:
        st.info("No mission-aligned pages with very few views found.")

    section_header("Admin / noise-heavy areas")
    admin_umap = umap_df[umap_df["journey_stage"].isin(_admin_stages)].copy()
    st.markdown(
        f"**{len(admin_umap):,} pages** are classified as Admin / Noise or "
        f"Unclassified, accounting for **{admin_share * 100:.1f}%** of total views. "
        "High admin traffic can make mission-aligned pages harder to surface."
    )
    st.dataframe(
        admin_umap.sort_values("views", ascending=False)
        [["canonical_title", "journey_stage", "scope", "views"]]
        .head(20)
        .rename(columns={
            "canonical_title": "Page title",
            "journey_stage": "Stage",
            "scope": "Site scope",
            "views": "Views",
        }),
        use_container_width=True, hide_index=True,
    )

    if "scope" in umap_df.columns:
        section_header("Upopolis Main vs Upopolis Island")
        scope_counts = (
            umap_df.groupby("scope")
            .agg(pages=("canonical_title", "count"), views=("views", "sum"))
            .reset_index()
        )
        scope_counts["view_share"] = (
            scope_counts["views"] / scope_counts["views"].sum() * 100
        ).round(1)
        st.dataframe(
            scope_counts.rename(columns={
                "scope": "Scope",
                "pages": "Pages",
                "views": "Total views",
                "view_share": "View share (%)",
            }),
            use_container_width=True, hide_index=True,
        )

    section_header("Practical recommendations")
    st.markdown(
        "1. **Review orphan pages** in Medical Information, Coping, and Peer "
        "Support stages — these may need better navigation links or promotion.\n"
        "2. **Audit Admin / Noise pages** — pages generating many views but "
        "little mission value may warrant restructuring or redirection.\n"
        "3. **Strengthen ideal journey pathways** — stages flagged as "
        "'Needs review' across multiple journeys are high-priority for "
        "content teams to investigate.\n"
        "4. **Compare Main vs Island** — if mission-aligned stages are "
        "concentrated on one site, cross-linking may improve discovery.\n"
        "5. **Use these findings as starting points**, not conclusions — "
        "complement with user interviews or usability testing."
    )

# ==========================================================================
# Tab 7 — Limitations  (Steps 12–13)
# ==========================================================================
with tabs[6]:
    section_header(
        "What this analysis cannot tell us (Steps 12–13)",
        "Honest description of the limits of aggregate page-view data.",
    )
    callout(
        "This analysis supports <strong>program and design insight</strong>. "
        "It is not suitable for clinical risk prediction or individual "
        "user monitoring.",
        kind="warn",
    )

    limitations = [
        (
            "No session-level tracking",
            "The GA4 export gives us total views per page over the window. "
            "It does not say which user viewed which page, in what order, or "
            "whether the same person ever returned.",
        ),
        (
            "We cannot prove a user moved from one page to another",
            "The 'journeys' here are ideal patterns we hope users follow, "
            "compared against aggregate attention. They are not observed paths.",
        ),
        (
            "Page titles are an imperfect description of content",
            "A page titled 'Coping with a sick parent' is easy to classify; "
            "a page titled 'Sarah's story' may be deeply mission-aligned but "
            "invisible to a keyword rule.",
        ),
        (
            "Page views may include some bot or crawler traffic",
            "The bot-aware audit notebook has more detail. This notebook does "
            "not re-run that filtering — raw view counts are used here.",
        ),
        (
            "Ideal journeys are hypothetical",
            "The five journey templates are designed by the team based on "
            "program goals. They represent expected needs, not confirmed "
            "user behavior.",
        ),
        (
            f"The {embedding_method} layout is a similarity map, not a flow",
            f"{embedding_method} places pages with similar titles close "
            "together. Proximity does not mean users moved between those pages.",
        ),
    ]
    for heading, detail in limitations:
        with st.expander(heading):
            st.markdown(detail)

    section_header("Conclusion (Step 13)")
    st.markdown(
        "This notebook gives Upopolis a practical journey map using the data "
        "currently available. It does not replace BigQuery or session-level "
        "tracking. What it does do is make the **shape of the platform's "
        "content ecosystem visible** and let the team ask: *given the journeys "
        "we want people to be able to take, are the right kinds of content "
        "getting reached?*\n\n"
        "If the team later gains access to session-level data, the same stage "
        "labels, ideal-journey definitions, and attention thresholds defined "
        "here can be reused to upgrade this from an aggregate map to a true "
        "journey-flow analysis."
    )

    if summary and "limitations" in summary:
        section_header("Limitations recorded in the analysis outputs")
        for lim in summary["limitations"]:
            st.markdown(f"- {lim}")


