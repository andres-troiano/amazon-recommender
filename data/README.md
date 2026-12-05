# Datasets

This directory holds **local** raw and processed data used by the research protocols. Contents under `raw/` and `processed/` are **gitignored** and must not be committed.

Project overview: [`../README.md`](../README.md) · Preparation details: [`../docs/reproducibility.md`](../docs/reproducibility.md)

---

## Layout

```text
data/
├── raw/                  # Downloaded / extracted source files (local)
├── processed/
│   ├── protocol_v1/      # Electronics canonical table, splits, snapshots
│   └── movielens_1m/     # MovieLens 1M canonical table, splits, snapshots
└── README.md
```

---

## Amazon Electronics (5-core)

| Field | Detail |
|---|---|
| Name | Stanford SNAP / UCSD Amazon Product Reviews — **Electronics 5-core** |
| Typical source file | `reviews_Electronics_5.json.gz` (JSON lines; gzip supported) |
| Expected placement | Configurable via project config `RAW_REVIEWS_PATH` (commonly under `data/raw/`) |
| Scale (this project) | 1,689,188 reviews · 192,403 users · 63,001 items |
| Fields used | `reviewerID` → user · `asin` → item · `overall` → rating · `unixReviewTime` → timestamp |

**Citation (academic use):** McAuley et al., Amazon product review resources (UCSD / SNAP Electronics 5-core). Document the exact snapshot you obtain; upstream hosting locations change over time.

**Licensing / redistribution:** Public redistribution rights for the Electronics dump and derived tables are **not established in this repository**. Do **not** commit raw or processed Electronics files. Treat any sharing outside personal research use as unresolved unless you independently confirm the applicable terms.

**Preparation (Protocol v1):**

```bash
uv run python src/pipeline.py prepare-data --split g1
uv run python src/pipeline.py build-snapshots --split g1
```

Outputs land under `data/processed/protocol_v1/` (manifests, canonical interactions, `g1` splits, snapshots).

---

## MovieLens 1M

| Field | Detail |
|---|---|
| Name | GroupLens **MovieLens 1M** |
| Archive | `ml-1m.zip` |
| Known MD5 | `c4d9eecfca2ab87c1945afe126590906` |
| Expected placement | e.g. `data/raw/movielens_1m/ml-1m.zip` (extract `ratings.dat`, `users.dat`, `movies.dat` as required by the loader) |
| Scale | 1,000,209 ratings · 6,040 users · 3,706 rated items (~3,900 movies in metadata) |

**Official source:** [GroupLens MovieLens datasets](https://grouplens.org/datasets/movielens/)

**Citation:** F. Maxwell Harper and Joseph A. Konstan. 2015. The MovieLens Datasets: History and Context. *ACM Transactions on Interactive Intelligent Systems (TiiS)* 5, 4.

**Usage / redistribution (from the dataset README):** Research use is permitted under GroupLens conditions, including citation. **Do not redistribute the data** without separate permission from GroupLens. This repository does **not** ship MovieLens files and does not grant redistribution rights.

**Preparation:**

```bash
uv run python src/pipeline.py prepare-data --split ml1m_g1 --dataset-id movielens_1m
uv run python src/pipeline.py build-snapshots --split ml1m_g1
```

Outputs land under `data/processed/movielens_1m/`. Cutoffs and MovieLens-specific protocol rules: [`../docs/research/movielens_1m_protocol_addendum.md`](../docs/research/movielens_1m_protocol_addendum.md).

---

## Checksums and integrity

| Artifact | Digest |
|---|---|
| `ml-1m.zip` | MD5 `c4d9eecfca2ab87c1945afe126590906` |

Electronics source checksums depend on the exact file you download; record them locally. Processed-table integrity for historical runs is captured in experiment manifests and preservation JSON under `experiments/` / private archives—not by committing the tables themselves.

---

## Policy

- Never commit `data/raw/**` or `data/processed/**`.
- Prefer documenting acquisition steps over bundling datasets.
- No project OSS license grant for third-party datasets is implied by this README.
