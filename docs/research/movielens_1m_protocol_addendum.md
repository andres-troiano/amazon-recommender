# MovieLens 1M — Protocol Addendum (`ml1m_g1`)

**Version:** 1.0 (Stage A / M5.0 freeze)  
**Date:** 2026-12-04  
**Parent specification:** `docs/research/evaluation_protocol.md` (unchanged)  
**Scope:** Stage A data integration and Stage B Validation pilot (`M5.1`) using MovieLens 1M.

This addendum defines only the dataset-specific parameters, schema mapping, frozen global cutoffs, and provenance caveats required to run the existing evaluation protocol on **MovieLens 1M** without modifying `docs/research/evaluation_protocol.md` or any Amazon Electronics namespaces.

---

## 1. Dataset provenance and usage conditions

- **Dataset:** GroupLens MovieLens 1M (`ml-1m`, stable release).
- **Source URLs:**
  - Landing page: <https://grouplens.org/datasets/movielens/1m/>
  - Archive: <https://files.grouplens.org/datasets/movielens/ml-1m.zip> (`5,917,549` bytes)
  - Checksum file: <https://files.grouplens.org/datasets/movielens/ml-1m.zip.md5> (`MD5 = c4d9eecfca2ab87c1945afe126590906`)
  - Archive SHA-256: `a6898adb50b9ca05aa231689da44c217cb524e7ebd39d264c56e2832f2c54e20`
- **Usage license and citation:**
  - Research use only; no redistribution without separate permission; no commercial or revenue-bearing use without permission; no stated or implied endorsement by the University of Minnesota or GroupLens Research Group.
  - Required citation: F. Maxwell Harper and Joseph A. Konstan. 2015. *The MovieLens Datasets: History and Context.* ACM Transactions on Interactive Intelligent Systems (TiiS) 5, 4, Article 19 (December 2015), 19 pages. `DOI:10.1145/2827872`.
- **Expected vs. observed counts:** `1,000,209` ratings across `6,040` users and `3,706` rated items (out of `3,883` catalog entries in `movies.dat`), `0` malformed rows, `0` duplicate `(user_id, item_id)` pairs.

---

## 2. Canonical schema and feature restrictions

`ratings.dat` uses headerless `::`-delimited fields `UserID::MovieID::Rating::Timestamp` (Latin-1). It is ingested into the existing canonical schema:

| Source field | Canonical column | Type / preserved semantics |
|---|---|---|
| `UserID` | `user_id` | String canonical ID (`"1"`..`"6040"`) |
| `MovieID` | `item_id` | String canonical ID (subset of `"1"`..`"3952"`) |
| `Rating` | `rating` | `double` whole-star `{1.0, 2.0, 3.0, 4.0, 5.0}` |
| `Timestamp` | `unix_timestamp`, `timestamp_utc` | `long` UTC Unix epoch seconds (`time(2)`), second-level resolution preserved |

- **Non-interaction files excluded from modelling:** `users.dat` (gender, age, occupation, zip-code) and `movies.dat` (titles, genres) are inventoried only for provenance (`3,883` movies; `6,040` users) and are **never** used as model features, candidate filters, or fallback priors.
- **No extra k-core filtering:** All `1,000,209` interactions are retained; low ratings (`1–3`) remain in `S_u` (seen-item masks) and warm rating-pair counts, and positive relevance remains `rating >= 4.0` (`575,281` ratings, `57.52%`).

---

## 3. Frozen global chronological split (`ml1m_g1`)

Cutoffs are UTC midnight boundaries chosen solely from descriptive temporal volume targeting ~80% / 10% / 10% Train / Validation / Test shares before observing any model results:

| Partition | Boundary rule (UTC) | Rows | Share | Observed window |
|---|---|---:|---:|---|
| **Train** | `t < 975715200` (`< 2000-12-02T00:00:00Z`) | 797,116 | 79.69% | `2000-04-25T23:05:32Z` – `2000-12-01T23:59:57Z` (220.04 days) |
| **Validation** | `975715200 <= t < 978134400` (`[2000-12-02, 2000-12-30)`) | 103,106 | 10.31% | `2000-12-02T00:00:24Z` – `2000-12-29T23:59:35Z` (28.00 days) |
| **Test** | `t >= 978134400` (`>= 2000-12-30T00:00:00Z`) | 99,987 | 10.00% | `2000-12-30T00:00:41Z` – `2003-02-28T17:49:50Z` (790.74 days) |

- **Boundary tie check:** `0` interactions have `unix_timestamp == 975715200` and `0` interactions have `unix_timestamp == 978134400`; no identical timestamps cross partition boundaries.
- **Snapshots:**
  - `ml1m_dev_train_to_val` (History = Train, Evaluation = Validation, cutoff `975715200`): `|U_H| = 5,390`, `|I_H| = 3,662`, `Rule A = 509` (`13,792` targets), `Rule B = 509` (`13,792` targets, `0` zero-positive Rule A users), `Cold users = 623` (`45,965` targets), `Warm rating pairs = 25,718`.
  - `ml1m_final_trainval_to_test` (History = Train + Validation, Evaluation = Test, cutoff `978134400`, characterized descriptively only; **locked out from M5.1 modeling/scoring**): `|U_H| = 6,013`, `|I_H| = 3,678`, `Rule A = 1,160` (`52,297` targets), `Rule B = 1,158` (`52,182` targets, `2` zero-positive Rule A users), `Cold users = 27` (`2,096` targets), `Warm rating pairs = 96,290`.

---

## 4. Approved future final-evaluation horizons (not executed in feedback benchmark)

Reserved for a **later** final evaluation milestone only (recorded here; **not** scored during the feedback-representation benchmark):

| Horizon | Window (UTC) | Notes |
|---|---|---|
| **Primary** | Full remaining Test: `t >= 2000-12-30` | Original frozen protocol |
| **Secondary matched** | `[2000-12-30, 2001-01-27)` (28 days, exclusive end) | Same Train+Validation history and frozen artifacts; reconstruct targets/cohorts for the shorter window |

Horizons are **nested**, not independent holdouts. Both use snapshot history cutoff `T2 = 978134400` for the final Train+Val fit when that milestone is authorized.

---

## 5. Methodological caveats specific to MovieLens 1M

1. **Rating-submission timestamps vs. watch/consumption timestamps:** `ratings.dat` timestamps (`time(2)`) record when a user submitted a star rating on MovieLens.org, not when they watched the movie. `48.2%` of users (`2,910 / 6,040`) completed all of their ratings within under 1 hour (median active span `0.0471` days = `67.8` minutes; `62.9%` within 1 day), reflecting onboarding rating bursts across previously watched films.
2. **Retrospective >=20-rating selection:** GroupLens included only users who joined MovieLens in 2000 and recorded at least 20 ratings across the full 2000–2003 horizon (`global min = 20`). Consequently, the `105` Train users who had `< 20` ratings before `T1` (`34` of `509` Dev Rule B users) were guaranteed by dataset construction to return after `T1`.
3. **Front-loaded 2000 cohort and Test horizon:** `90.46%` of ratings occur in 2000 (`904,757`), causing Validation (`28` days) to capture `623` December-joining cold users alongside `509` warm Rule B users, while Test spans `790.74` days (`2000-12-30` to `2003-02-28`) with only `27` cold users.
4. **Namespace isolation:** All MovieLens processed data (`data/processed/movielens_1m`), model artifacts/runs (`artifacts/movielens_1m`), and MLflow experiment (`movielens_1m_pilot`) are strictly isolated from Amazon Electronics (`data/processed/protocol_v1`, `artifacts/protocol_v1`).
