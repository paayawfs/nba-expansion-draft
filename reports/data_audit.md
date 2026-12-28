# Milestone 1: data audit

Checked 2026-12-28. No modelling was done.

## Decisions from Paa

- Private use.
- The simulated draft happens this season (June 2027), on current rosters.
- The protection score must count future money owed, not only next season's salary.
- Capped extensions are right-censored, like max contracts.
- Any source that works and can be cited may be used. This replaces the handoff's rule to stop at blocked sources.
- The 2004 check is dropped.

## Sources

| Need | Source | Coverage found | Verdict |
|---|---|---|---|
| Signing dates and types | NBA.com player movement feed | July 2015 to 2026-12-26; 4,685 signings, all with NBA player IDs | Use |
| Salary by season | `gabriel1200/site_Data`: `nba_salaries_master.csv`, `year_salaries.csv` | 1990-91 to 2025-26 across the two files | Use |
| Current contracts and options | Same repo: `nba_salaries.csv`, `nba_options.csv` | 2026-27 onward, updated 2026-12-26, all 30 teams | Use |
| Signed terms, options, qualifying offers, waivers | Fanspo player transaction pages | All 1,086 players needed, read 2026-12-28; entries back to 2000 | Use (added in milestone 2) |
| Contract type | Same repo: `nba_payroll_history.csv` | 2013-14 to 2025-26; type missing on 45% of all rows | Use as support |
| Cap, tax, aprons | Same repo: `cap.csv` | 1984-85 on; future years are projections | Use |
| Impact metric (LEBRON), minutes, games, age | Same repo: `lebron.csv` | 2009-10 to 2026-27 | Use |
| Detailed box score rates | Same repo: `pbp_totals.csv` | 2000-01 to 2023-24; exactly 500 players a year from 2017-18, so probably truncated | Use with care |
| Passing and scoring | Same repo: `passing.csv` | 2013-14 to 2026-27 | Use |
| Stats via `nba_api` | stats.nba.com | All requests timed out from this machine | Not working |
| Injuries, 2010-2020 | Kaggle `ghopkins/nba-injuries-2010-2018` | 2010-10-03 to 2020-10-06, 27,105 rows, CC0 | Use |
| Injuries, 2016-2025 | Kaggle `jacquesoberweis/2016-2025-nba-injury-data` | 2016-10-25 to 2025-01-12, 16,873 rows, licence "Unknown" | Use |
| Injuries, 2025 on | `nbainjuries` package | Documented from 2021-22; not run. Needs Python 3.10+ and Java, neither found here | Needs setup |

## Provenance and terms

- `site_Data` has no licence. Its code shows contract data scraped from Spotrac and cap data from RealGM.
- Spotrac (HTTP 402) and RealGM (HTTP 403) refused automated reads, so their terms were not read.
- NBA.com's terms allow private, non-commercial use of statistics with attribution. They restrict comprehensive, regularly updated statistics databases.
- `totals.csv` and `scoring.csv` have Basketball Reference-style columns. Origin not confirmed. Avoided, because the handoff excludes that site and other files cover most of the need.
- Snapshot to cite: `site_Data` commit `e61d4856ef` (2026-12-26) for current contracts.

## Does the join work?

Signings labelled "Contract" in the NBA.com feed, matched to a first-season salary by NBA player ID:

| Summers | Matched |
|---|---|
| 2015-2016 | 80-81% |
| 2017-2026 | 88-98% |

This shows that a salary exists, not that it belongs to that deal. The 20-deal hand check in milestone 2 tests that.

## Training window

Usable signings per summer: standard deals, rest-of-season deals and extensions, minus players waived by the same team before 1 November.

| 2015 | 2016 | 2017 | 2018 | 2019 | 2020 | 2021 | 2022 | 2023 | 2024 | 2025 | 2026 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 216 | 237 | 200 | 202 | 215 | 192 | 212 | 192 | 203 | 196 | 185 | 139 |

2026 is a partial year.

**Recommendation: start with summer 2017.**

- Dated signings only begin in July 2015, so the handoff's 2011-12 start is not possible with this feed.
- 2015 and 2016 match worst. In 2016 the cap jumped from $70.0M to $94.1M, which distorted prices.
- 2017 is the first summer of the 2017 CBA.
- Starting in 2020 cuts training data through 2024 from 1,612 signings to 995. Starting in 2023, when the current CBA began, leaves 399.

Proposed split: train 2017-2022, tune on 2023-2024, test on 2025-2026. Compare 2015, 2017 and 2020 starts, and extra weight on recent summers, using the tuning years only.

## Gaps

1. Resolved in milestone 2: Fanspo gives length and total as signed for most deals.
2. The feed does not mark Exhibit 10 deals. The early-waiver filter is an approximation.
3. The feed has no option decisions, qualifying offers or matched offer sheets. Fanspo has them; they are collected but not hand-checked.
4. Extensions start in a later season than they are signed, so they need separate matching. Done and tested in milestone 2.
5. From 2017 on, about 12-28% of usable signings (depending on the summer) have no LEBRON row for the prior season. Some are players with no prior NBA season.
6. Rebounds, blocks and similar rates after 2023-24 were not found in the files checked.
7. Injury data after 2025-01-12 is missing until `nbainjuries` is set up. This affects the current-roster lists.
8. The current contract file has 19 repeated player IDs and 13 players with no ID. Some repeats may be dead money or traded players.
9. Not checked: height, draft slot, and team win % by season. Caps projected at signing were found in milestone 2.

## Sources

- NBA.com: https://stats.nba.com/js/data/playermovement/NBA_Player_Movement.json
- NBA.com terms: https://www.nba.com/termsofuse
- site_Data: https://github.com/gabriel1200/site_Data
- Injuries 2010-2020: https://www.kaggle.com/datasets/ghopkins/nba-injuries-2010-2018
- Injuries 2016-2025: https://www.kaggle.com/datasets/jacquesoberweis/2016-2025-nba-injury-data
- nbainjuries: https://pypi.org/project/nbainjuries/
