# Upopolis — Content Journeys Analysis

**Scope:** `page_views` section of `Google Analytics/Reports_snapshot.csv`
**Method:** canonicalization + TF-IDF k-means + structural classification + token-cooccurrence PageRank
**Branch:** `feat/content-journeys`
**Script:** `analysis/content_journeys/run.py`

---

## What's here

The snapshot has 441 distinct page titles with 3,803 total views across 28
days. We cannot build a true Markov chain of page-to-page transitions because
the GA4 export only gives aggregates — for that we'd need BigQuery event
export. But the page-title catalogue itself is a goldmine that nobody in the
existing report has mined: it reveals the shape of the content universe, the
specific programs Upopolis runs, and which content is actually getting
attention.

TL;DR findings (each expanded below):

1. **8 pages are responsible for 50% of all views.** The content distribution
   is extraordinarily head-heavy.
2. **48.2% of pages have exactly one view** in the 28-day window. Half the
   content catalogue is orphan pages.
3. **Home + Webinars + Docs Archive = 46.1% of views.** The "top of funnel"
   admin/landing surfaces dominate; actual content pages are a minority.
4. **Medical content = 4.2% of views. Coping content = 3.4%.** The
   mission-aligned content — the stuff the platform exists to deliver — is a
   rounding error in the traffic distribution.
5. **18.4% of all views are bot/crawler/login/pagination noise.** After
   cleanup, the "real" content surface is 3,105 views over 392 pages.
6. **Discovery: bilingual Canadian French content exists** but got 18 total
   views in 28 days. Four "Crew" community groups have EN/FR parallel
   titles. Engagement with French content is effectively zero.
7. **Discovery: a whole secondary platform — "Upopolis Island" — has 67
   pages and 350 views (11.3% of clean views).** The existing report never
   mentions it. Island hosts specialized support spaces: Grief Island,
   Sibling Island, YAP (Youth of Adult Patients) Island, ACL Buddies Program.
8. **Discovery: 8 disease-specific "Crew" communities** (Crohn's & Colitis,
   Cardiology, Cancer, Scoliosis, etc.) with their own Home/Members/Forum/
   Media pages. Many are bilingual.
9. **The most PageRank-central pages on the platform are the user-activity
   feeds** (Groups – Activity – Mary-Grace.W, Priya Khilosiya, etc.) — the
   same pages flagged in the DQ audit as PII-leaky. The platform's social
   graph, as inferred from titles, is user-centric, not content-centric.
10. **The TF-IDF k-means clustering collapses 94% of pages into a single
    generic cluster** — a strong signal that title-only embeddings lack the
    resolution to produce a useful content taxonomy. A second-pass semantic
    taxonomy would need sentence-transformer embeddings or the actual page
    body text.

---

## 1. Head-tail: the platform is extraordinarily top-heavy

![head tail curve](charts/02_head_tail_curve.png)

After removing noise (login, pagination, search-result, junk pages), the
cumulative view share crosses 50% at rank **8** and 80% at rank **49**. The
remaining 343 pages share the other 20%. A classic long-tail distribution
would have 50% at rank 10–20 and 80% at rank 80–100. Upopolis's distribution
is *far more concentrated*.

![page popularity histogram](charts/05_page_popularity_histogram.png)

Orphan page fraction (single-view pages in 28 days): **48.2% (189 of 392
cleaned pages)**. Another 18.6% have 2–3 views. Two-thirds of the content
catalogue is effectively unused in any given 28-day window.

**What this means for the team.** The content library has been growing but
the audience hasn't found most of it. Two possible causes:

- **Discoverability gap.** No topic pages, no "related posts", no
  category navigation. If you don't land on it from the Home page, you never
  see it. This is the likely culprit given that the top 10 pages include the
  Home page and two directory index pages.
- **Demand / supply mismatch.** The content being produced doesn't match
  what users search for. Unlikely on its own — the search-result pages in the
  snapshot have 9 total views, so search is barely used.

The first hypothesis is cheaper to test (add category index pages) and
cheaper to fix.

---

## 2. Structural distribution: where the views actually go

![structure shares](charts/01_structure_shares.png)

```
structure                views   pages    share
other                      816     276    26.3%
home                       706      10    22.7%
webinars                   399       2    12.9%
docs_archive               325       2    10.5%
group_activity             268      34     8.6%
medical_content            129      21     4.2%
admin_policy               122       6     3.9%
professional_content       108       4     3.5%
coping_content             105      22     3.4%
blog_news                   74       4     2.4%
private_messages            44       5     1.4%
user_profile                 9       6     0.3%
```

Two things to notice:

**First**, "home" alone is 22.7% of views across just 10 pages. But those 10
pages aren't the single Home page — they include `Home – Crohn's & Colitis
Crew`, `Home – Cardiology Crew`, `Home – Scoliosis Crew`, `Home – ACL Buddies
Program`, `Home – All Things Upopolis`, `Home – Upopolis Grief Island`, and
so on. These are the landing pages of individual support communities. That's
a significant discovery: **Upopolis is a federation of ~10 sub-communities,
each with its own Home**. The existing report treats it as a single monolithic
platform.

**Second**, `medical_content` (condition-specific) + `coping_content`
(navigating illness, grief, parental illness) = 7.6% of views total. This
is the platform's *core mission* content, and it accounts for less than 1
in 12 views. The rest is:

- Admin (Home pages, login, Privacy, Contact)
- Social surface (Groups – Activity, Friends & Groups, Messages)
- Reference (Docs Archive, Webinars)

If KHLF's theory of change is "deliver educational and emotional support
content to hospitalized children", this data says **users are showing up and
poking around, but they are not reaching the mission content**. The content
is there — 43 pages under medical + coping — but it's invisible inside the
site hierarchy.

---

## 3. The two-platform discovery: Upopolis main + Upopolis Island

![scope split](charts/03_scope_split.png)

```
scope      views    pages    share
main       2690     305      86.6%
island     350       67      11.3%
unknown    65        20       2.1%
```

The `- Upopolis Island` suffix appears on 67 pages with 350 views. This is
a **secondary site** with a separate login (`Login Upopolis Island` — 113
views, the 4th most-viewed page on the entire platform), its own Docs
Archive, its own user profiles (`Vanessa.Upop – Upopolis Island`), its own
management screens, and a separate `Connexion l'île Upopolis` French
landing page.

The Island contains specialized support spaces that don't appear on the
main site:

| Space | Purpose | Home views |
|---|---|---:|
| **Upopolis Grief Island** | Children coping with bereavement | 13 |
| **Upopolis Sibling Island** | Siblings of hospitalized children | 12 (Part 1 narrative) |
| **Upopolis YAP Island** | Youth of Adult Patients | 4 (Part 1 narrative) |
| **ACL Buddies Program** | Peer support buddy-matching | 10 home + 13 docs + 4 manage |

None of these appear anywhere in `upopolis_ml_report.md`. The existing report
treats "Upopolis" as one thing and proposes models that lump everyone
together. The reality is a two-tier platform where Island hosts the most
*specialized* (and therefore most mission-critical) support communities.

**Action.** Any retention / churn / cohort analysis should be stratified
by `scope in {main, island}`. Island is a different product used by a
different subset of users with different expectations. Aggregating them
hides everything interesting.

---

## 4. The "Crew" discovery: disease-specific support communities

The snapshot contains eight condition-specific community groups, each with
multiple sub-pages (Home, Members, Forum, Media, Manage). Four of them have
EN/FR parallel titles:

| Crew / Program | Type | Bilingual | Total views seen |
|---|---|---|---:|
| Crohn's & Colitis Crew | Chronic GI condition | Yes (`L'Équipe Crohn et Colite Ulcéreuse`) | 11 |
| Cardiology Crew | Heart conditions | Yes (`L'Équipe Cardiologie`) | 3 |
| Cancer Crew | Pediatric oncology | Yes (`L'Équipe Cancer`) | 2 |
| Scoliosis Crew | Spine condition | No | 9 |
| ACL Buddies Program | Peer buddy-matching | No | 27 |
| Upopolis Grief Island | Bereavement | No | 13 |
| Upopolis Sibling Island | Siblings of patients | No | 12 |
| Upopolis YAP Island | Youth of adult patients | No | 4 |

**The bilingual content is underused.** All nine French-identifiable pages
together got **18 views** in 28 days — one view every 1.5 days on a site
operated from Canada where French is an official language. Either:

- The French-speaking user base is not finding the French content (a
  discoverability problem — likely no language selector on the landing page).
- The French-speaking user base is using the English content (a UX /
  preference problem).
- The French-speaking user base effectively doesn't exist (a marketing /
  partnership problem).

All three are interesting and all three have different fixes. **The existing
report's geographic expansion model (Model 7) proposes localization to China
and Singapore, but misses that there's already unused French localization
on the platform.**

---

## 5. What the PageRank graph says about "most influential" content

Because we don't have real transition data, we approximate the site graph by
computing token co-occurrence between page titles and running PageRank on the
resulting network. It's a weak signal, but it highlights pages that are
*semantically central* to the catalogue.

Top 10 pagerank pages (with views for context):

| Rank | Page | Views | PR |
|---|---|---:|---:|
| 1 | Groups – Activity – Vanessa.Upop | 6 | 0.0376 |
| 2 | Friends & Groups – Activity – Priya Khilosiya | 43 | 0.0359 |
| 3 | Friends & Groups – Activity – Pratik Dangi | 5 | 0.0359 |
| 4 | Groups – Activity – Krista Upop Manager | 12 | 0.0338 |
| 5 | Groups – Activity – Jes Upop Coordinator | 13 | 0.0330 |
| 6 | Groups – Activity – Mary-Grace.W | 65 | 0.0321 |
| 7 | Groups – Activity – Priya Khilosiya | 25 | 0.0320 |
| 8 | Groups – Activity – Pratik Dangi | 4 | 0.0320 |
| 9 | Home – Crohn's and Colitis Crew / L'Équipe Crohn et Colite Ulcéreuse | 5 | 0.0299 |
| 10 | Groups – Activity – Claire.S (UPal) | 19 | 0.0298 |

**Nine of the top ten are user-activity feeds.** These are the PII-leaking
pages flagged in the DQ audit. In graph-centrality terms the site's
"backbone" is people's activity streams, not content — which is consistent
with Upopolis being a social platform, not a media site. But in practice
this means that **the most-linked-to pages on the site are the ones that
shouldn't be indexed by analytics at all** (for privacy) and shouldn't be
the ones driving strategic content decisions (because they aren't content).

The non-user-activity pages that DO break into the pagerank top 20 — and
that are therefore the *content-side* graph centers:

| Page | Views | PR |
|---|---:|---:|
| Navigating tough times: how to cope when a parent is sick | 61 | 0.0204 |
| Process for becoming a Child Life Specialist | 32 | 0.0204 |
| Docs – ACL Buddies Program | 13 | 0.0204 |
| Upopolis Sibling Island: A Space Where the Focus is the Siblings: Part 1 | 12 | 0.0204 |
| 10 ways to support youth navigating the illness of a parent or caregiver | 10 | 0.0204 |
| Home – ACL Buddies Program | 10 | 0.0204 |
| Upopolis Grief Island | 13 | 0.0204 |
| Emma's Epilepsy Experience | 1 | 0.0204 |

These are the pieces of content that, in a cleaned graph, would be the
"hub" articles. If I were advising the KHLF content team on what to invest
in, these eight pages would be the list: peer narratives, parent-illness
coping, Child Life training, sibling support, ACL Buddies. Every one is
mission-aligned.

---

## 6. Semantic clustering: what TF-IDF k-means can and cannot do here

Output of the 8-cluster k-means run:

```
cluster_id                          name              n_pages   total_views   share
         3  upopolis / groups / activity                  302         2920      94.1%
         2  krista upop / krista / manager                 11           37       1.2%
         1  upopolis / author / author upopolis            10           34       1.1%
         4  crohn / crohn colitis / colitis                 6           33       1.1%
         0  pratik / pratik dangi / dangi                   6           30       1.0%
         7  university / college                           12           24       0.8%
         5  disease                                         8           15       0.5%
         6  disorders                                       4           11       0.4%
```

![semantic clusters](charts/04_semantic_clusters.png)

Cluster 3 absorbs 94% of pages and views. That's a **failure mode of
title-level TF-IDF** — when the dominant vocabulary is "upopolis / groups /
activity / home" across most of the catalogue, k-means collapses everything
that isn't in a tight sub-theme into that macro-cluster.

The micro-clusters are somewhat interesting — they pick out specific staff
members (Krista Upop Manager, Pratik Dangi — people whose names appear in
multiple page titles because they authored content or manage groups), the
Crohn's & Colitis Crew, and a vague "university/college" theme (probably
post-secondary transition resources).

**Honest assessment.** TF-IDF on short titles can't produce a useful
semantic taxonomy here. A better approach would be:

1. Use sentence-transformer embeddings on titles (`all-MiniLM-L6-v2`) + HDBSCAN
   or BERTopic — not tried here because Python 3.14 wheels aren't available
   for BERTopic and a clean manual semantic tagging is more interpretable
   than a bad cluster.
2. Use the page body text (not in the GA4 export) to produce real topic
   models.
3. Accept the structural classifier (section 2 above) as the best taxonomy
   available from this data.

I've documented the attempt so future analysis knows which approach to skip.

---

## 7. Recommendations

1. **Add category index pages.** The single biggest discoverability win is
   also the simplest: a "Browse by condition" / "Browse by topic" page. The
   current structure has ~45 pieces of mission content dispersed across 45
   unrelated URLs with no navigational spine.
2. **Retire the Upopolis/Island distinction OR document it.** If Island is
   a product, market it. If it's legacy, consolidate. The current mid-state
   splits a small user base across two logins.
3. **Fix the French content discoverability.** 18 views / 28 days on 9
   bilingual pages is not usage; it's effectively dead code. A language
   selector on the landing page plus a French-content index would cost
   less than a week of work.
4. **Stratify all downstream ML by scope.** Main vs Island are different
   products. Cohort retention, churn, engagement metrics should be computed
   separately.
5. **Retire the GA4 title-based content analysis.** Invest one sprint in
   exporting to BigQuery so that *real* body text, not 441 short titles,
   is available for topic modelling.
6. **Promote the eight mission-aligned "hub" pages.** Based on cleaned
   PageRank, these are the articles that earn their keep. Feature them in
   Home or as "editors' picks":
   - Navigating tough times: how to cope when a parent is sick
   - 10 ways to support youth navigating the illness of a parent or caregiver
   - Process for becoming a Child Life Specialist
   - Upopolis Sibling Island: A Space Where the Focus is the Siblings: Part 1
   - Upopolis Grief Island
   - Docs – ACL Buddies Program
   - Home – ACL Buddies Program
   - Emma's Epilepsy Experience

---

## Appendix A — Reproducing this analysis

```bash
PYTHONPATH=. .venv/bin/python analysis/content_journeys/run.py
```

## Appendix B — Artifacts

| File | Contents |
|---|---|
| `cleaned_pages.csv` | 441 rows, with `canonical`, `scope`, `noise`, `structure` columns |
| `taxonomy.json` | Structural + cluster + PageRank results as machine-readable JSON |
| `charts/01_structure_shares.png` | Structural classification totals |
| `charts/02_head_tail_curve.png` | Cumulative view share (log-x) |
| `charts/03_scope_split.png` | Main vs Island vs Unknown |
| `charts/04_semantic_clusters.png` | TF-IDF k-means output |
| `charts/05_page_popularity_histogram.png` | Views-per-page buckets |
| `charts/06_top_pages.png` | Top 20 pages with structural highlighting |

## Appendix C — Limitations

- No real navigation data, so no true Markov chain or exit-page analysis.
- The PageRank signal is built from title-token co-occurrence, which
  systematically over-weights pages that share user names in titles (hence
  all the Group Activity pages at the top).
- Short-title TF-IDF can't resolve fine-grained topics. See section 6.
- The "other" structural bucket (26.3% of views, 276 pages) is a catch-all
  — everything not matching a classifier regex ends up here. A second pass
  with better regex or manual tagging would reduce it.
- The 28-day window means any seasonal content pattern is invisible.

---

*Generated by `analysis/content_journeys/run.py`. Dependent on DQ-audit
findings: pages filtered by `is_noise()` mirror the DQ audit's exclusion
rules, so the content analysis operates on the "clean" subset of 392 pages
and 3,105 views.*
