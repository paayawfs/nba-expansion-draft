# Milestone 4: price model and baseline

The model predicts a player's next deal as average yearly pay divided by the cap in its first season. Errors below are in points of cap: one point is about $1.65M in 2026-27.

## Result on the test summers (2025 and 2026)

Trained on 2017-2024. All settings were chosen on 2023-2024, before the test summers were scored.

| Model | Average miss | Better than baseline by (95% range) | Rank correlation 2025 / 2026 |
|---|---|---|---|
| Baseline: previous salary, age, minutes | 3.49 | | 0.57 / 0.66 |
| **LightGBM (main model)** | **2.65** | 0.85 (0.29 to 1.40) | 0.75 / 0.84 |
| XGBoost with censoring | 2.60 | 0.90 (0.35 to 1.43) | 0.80 / 0.86 |

The average miss covers the 168 test deals that were not at the minimum, the max or an extension limit. Rank correlation covers all 313.

LightGBM is the main model because it won on the tuning summers, 2.50 to 2.83. On the test summers the two are level, so the test gives no reason to switch.

## By price

| Actual price | Deals | Baseline miss | LightGBM miss | LightGBM lean | XGBoost miss |
|---|---|---|---|---|---|
| Under 5% | 75 | 3.57 | 2.31 | 1.74 too high | 1.59 |
| 5-10% | 49 | 2.52 | 2.64 | 0.62 too high | 2.37 |
| 10-20% | 33 | 3.14 | 3.42 | 0.58 too high | 4.53 |
| Over 20% | 11 | 8.35 | 2.60 | 0.50 too high | 4.62 |

- The gain comes from cheap and expensive players. **Between 5% and 20% of the cap, LightGBM is no better than the baseline.**
- For minimum players, LightGBM predicts under 3% of cap 76% of the time and XGBoost 88%.
- For max and capped deals, LightGBM falls short of the limit by 2.1 points on average, XGBoost by 3.3 and the baseline by 12.8.

## Largest misses

| Player | Signed | Actual | LightGBM | XGBoost |
|---|---|---|---|---|
| LeBron James, PHI | Jul 2026 | 2.4% | 24.4% | 23.3% |
| Cam Thomas, BKN | Sep 2025 | 3.9% | 21.9% | 8.8% |
| Damian Lillard, POR | Jul 2025 | 9.0% | 24.9% | 9.9% |
| James Harden, CLE | Sep 2026 | 19.5% | 32.9% | 36.7% |
| Walker Kessler, UTA | Jul 2026 | 19.6% | 6.8% | 2.1% |

Some of these depend on things the features do not hold, such as Lillard's injury in the 2025 playoffs.

## What drives the price (SHAP, test summers)

Average effect on the prediction, in points of cap. The three seasons of each feature are added together. Winning means the signing team won at least half its games the season before.

| Feature | All | Winning teams (193) | Losing teams (120) |
|---|---|---|---|
| Minutes | 1.82 | 1.87 | 1.75 |
| DPM offence | 1.58 | 1.61 | 1.54 |
| Previous salary | 1.00 | 1.01 | 0.98 |
| Playoff minutes | 0.75 | 0.85 | 0.59 |
| Points per 36 | 0.73 | 0.70 | 0.77 |
| Years with team | 0.73 | 0.74 | 0.71 |
| Age | 0.67 | 0.68 | 0.65 |
| LEBRON offence | 0.66 | 0.59 | 0.79 |

These show what the model uses, not what causes teams to pay.

## Choices tested on the tuning summers

| Change | LightGBM miss | XGBoost miss |
|---|---|---|
| Chosen setup | 2.50 | 2.83 |
| Start in 2020 instead of 2017 | 2.90 | 3.06 |
| Halve the weight every 2 years | 2.68 | 2.89 |
| Halve the weight every 4 years | 2.55 | 2.86 |
| Add draft pick | 2.54 | 2.89 |
| Add injury log | 2.51 | 2.91 |
| Remove previous salary | 2.59 | 2.94 |

- Starting in 2017 with equal weights was best. A 2015 start could not be tested, because the contracts table begins in 2017.
- Draft pick does not help, so it stays off.
- On the test summers, removing previous salary raises the LightGBM miss only from 2.65 to 2.68. The model is not just copying the last contract.

## Changed from milestone 3

- **Bug fixed:** extensions signed in 2026 had no previous salary, because pay for the season under way was not loaded. A test now covers this.
- **Injury log switched off.** It is blank for every signing after early 2025 and for all of today's players, so the model would have read "no log" as "low price". The model now reads 61 columns.

## Limits

- **LightGBM takes minimum and max deals at face value.** For a true superstar it predicts about the max, not what the player would get without one.
- **The tuning summers were used to compare about 240 settings** in two rounds, the second with a wider range, so 2.50 is flattering. The test number is the one to trust.
- **Few expensive deals:** only 11 test deals above 20% of cap were not limited.
- **DPM and LEBRON** are today's versions of past values, as noted in `features_check.md`.
