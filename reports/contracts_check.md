# Milestone 2: contracts table

Built 2026-12-28 from signings dated 2017-07-01 to 2026-12-25. All 23 tests pass.

## What was built

`python -m src.ingest.fanspo --fetch` caches the Fanspo pages and `python -m src.ingest.fanspo` reads them. `python -m src.ingest.contracts` then writes the tables to `data/processed/`:

| Table | Rows | Contents |
|---|---|---|
| `contracts` | 1,963 | One row per signed deal |
| `contract_seasons` | 3,726 | Salary for each season of each deal |
| `players` | 912 | Player ID and name |
| `cap` | 51 | Cap, tax and aprons; later than 2026-27 is projected |
| `excluded_signings` | 2,199 | Signings and trades left out, with the reason |
| `unmatched_names` | 172 | Source rows with no player match |
| `decisions_raw` | 3,503 | Options, qualifying offers and waivers, back to 2000. For stage 3; not hand-checked yet |

Deals: 1,266 standard, 455 rest-of-season, 152 veteran extensions, 90 rookie extensions.

| Signing year (July to June) | 2017 | 2018 | 2019 | 2020 | 2021 | 2022 | 2023 | 2024 | 2025 | 2026 |
|---|---|---|---|---|---|---|---|---|---|---|
| Deals | 203 | 202 | 222 | 188 | 220 | 190 | 205 | 204 | 191 | 138 |
| With a usable price | 178 | 173 | 204 | 172 | 205 | 172 | 188 | 190 | 174 | 137 |

1,793 deals have a usable price. Of those, 799 are at the minimum. 91 deals are flagged as max and 25 as capped extensions.

## How to read it

- **Price (`aav_cap_pct`)** is average yearly base pay divided by the cap in the first season. It uses exact salaries when the whole deal was paid out. Otherwise it uses the signed total, when that fits the salaries seen.
- **`years`** is the length as signed, including option years. `years_basis` says whether it came from Fanspo (1,614 deals) or from seasons paid (24). It is blank for 325 deals, 262 of them rest-of-season.
- **`seasons_seen`** is how many seasons were paid or are scheduled. A declined option, waiver or new deal makes it shorter than `years`.
- **`aav_pct_cap_at_signing`** divides by the cap known or projected on the signing date. It is blank where no projection was found.
- **Minimum deals** use the team's cap charge, not the player's pay, which can be higher because the league covers part of it.
- **Rest-of-season deals** are scaled up to a full season. 170 deals, 142 of them rest-of-season, have no price because too little was paid to scale reliably.

## Hand check

20 deals, drawn at random by type (seed 2026), compared with press reports. The draw deliberately includes more large deals than the table does.

| Player | Signed | In the table | Reported | Price | Length |
|---|---|---|---|---|---|
| Ben McLemore, MEM | 2017-07-06 | 2 seasons, $10.7M | [2 yr, $10.7M](https://www.espn.com/espn/print?id=19794020) | Match | Match |
| Patrick Williams, CHI | 2024-07-06 | 5, $90M | [5 yr, $90M](https://www.hoopsrumors.com/2024/07/patrick-williams-agrees-to-five-year-deal-with-bulls.html) | Match | Match |
| George Hill, MIL | 2021-08-06 | 2, $8M | [2 yr, $8M](https://www.hoopsrumors.com/2021/08/george-hill-plans-to-sign-with-bucks.html) | Match | Match |
| Quentin Grimes, PHI | 2025-09-30 | 1, $8.7M | [1 yr, $8.7M](https://www.espn.com.au/nba/story/_/id/46451477/quentin-grimes-signs-87-million-qualifying-offer-76ers) | Match | Match |
| Paul Millsap, DEN | 2020-12-02 | 1, $10M | [1 yr, $10M+](https://www.hoopsrumors.com/2020/11/nuggets-agree-to-re-sign-paul-millsap.html) | Match | Match |
| Tyus Jones, MEM | 2019-07-11 | 3, $24.0M | [3 yr, $24M base](https://espn.com/nba/story/_/id/27158333) | Match | Match |
| Wayne Ellington, MIA | 2018-07-13 | 1, $6.27M | [1 yr, $6.27M](https://www.hoopsrumors.com/2018/07/wayne-ellington-to-re-sign-with-miami.html) | Match | Match |
| Julius Randle, NOP | 2018-07-08 | 2 years, $17.7M | [2 yr, $18M, player option](https://www.hoopsrumors.com/2018/07/julius-randle-reaches-agreement-with-pelicans.html) | -2% | Match |
| Lauri Markkanen, CLE | 2021-08-28 | 4, $67.5M | [4 yr, $67M](https://www.espn.com/nba/story/_/id/32096028/) | Match | Match |
| Jimmy Butler, MIA | 2019-07-06 | 4, $140.8M | [4 yr, just under $141M](https://www.hoopsrumors.com/2019/06/heat-finalizing-sign-and-trade-for-jimmy-butler.html) | Match | Match |
| Nick Richards, CHA | 2023-03-22 | 3, $15M | [3 yr, $15M](https://www.hoopsrumors.com/2023/03/hornets-nick-richards-agrees-to-three-year-extension.html) | Match | Match |
| John Wall, WAS | 2017-07-26 | 4, $171M | [4 yr, $170M projected](https://www.espn.com/nba/story/_/id/20126796/) | Match | Match |
| De'Aaron Fox, SAS | 2025-08-04 | 4, $221.7M | [4 yr, $222M-$229M projected](https://www.hoopsrumors.com/2025/08/spurs-deaaron-fox-agree-to-four-year-max-extension.html) | Within 4% | Match |
| Ivica Zubac, LAC | 2024-09-03 | 3, $58.5M | [3 yr, $58.6M](https://www.nba.com/news/ivica-zubac-clippers-contract-extension) | Match | Match |
| Jaden McDaniels, MIN | 2023-10-23 | 5, $131M | [5 yr, $136M](https://www.nba.com/news/wolves-jaden-mcdaniels-agree-to-extension-2023) | -4% | Match |
| Cade Cunningham, DET | 2024-07-10 | 5, $224.2M | [5 yr, $224M, up to $269M](https://www.hoopsrumors.com/2024/07/pistons-to-sign-cade-cunningham-to-rookie-scale-max-extension.html) | Match | Match |
| Larry Nance Jr., CLE | 2018-10-15 | 4, $44.8M | [4 yr, $44.8M](https://www.hoopsrumors.com/2018/10/cavs-larry-nance-jr-agree-to-four-year-extension.html) | Match | Match |
| Alfonzo McKinnie, TOR | 2017-07-06 | 2, minimum | [2 yr, minimum](https://www.raptorshq.com/2017/7/10/15946816/salary-cap-update-toronto-free-agency-deals-trades-cj-miles) | Match on type | Match |
| Jared Butler, UTA | 2021-08-11 | 2, $0.9M a year | [2 yr, about $2.5M](https://www.sportskeeda.com/basketball/jared-butler-contract) | -26% a year | Match |
| Jordan Bell, CLE | 2020-06-29 | 2, amount not known | [2 yr, amount not disclosed](https://www.nba.com/news/report-jordan-bell-cavs-deal) | Not verified | Match |

- **Existence, player, team, first season:** 20 of 20 agree.
- **Length:** 20 of 20 agree, up from 14.
- **Price per year:** 17 of 20 are within 5%, up from 16. McKinnie matches on type only, Butler is 26% low, and Bell's amount was never reported.

Butler's gap is there because his price uses the first season's cap charge, and his second season was at a higher minimum. He is flagged as a minimum deal, so stage 1 will treat his price as an upper bound.

These are the same 20 deals as before, compared with the press figures collected then. Some of the fixes were prompted by them, so this is not a fresh test. A wider check: of 894 full-season deals above the minimum with a signed total, 847 are priced within 5% of it. That is partly circular, because some of those prices come from the signed total. The rest are mostly deals whose reported total includes bonuses, which the table leaves out.

## What was fixed

- **Length** now comes from the terms as signed. It is known for 1,445 of 1,508 deals that are not rest-of-season.
- **Missing deals:** 56 deals now come from Fanspo because the NBA.com feed lacks the signing. Most are sign-and-trades, some of which were previously inferred. New ones include Butler to Golden State, Schröder in 2025 and Harden's 2017 extension. Older deals that ran on into these now stop in the right season.
- **Possible sign-and-trades:** none are left unresolved. 19 were plain trades. Only 2 deals are still inferred without a listed signing.
- **Uncertain salaries** fell from 58 to 13. Wall's 2022 deal had carried Houston's $47M; it is now $6.6M a year.
- **Awards after signing** no longer raise the price. Eight rookie max deals (Cunningham, Dončić and others) are held at the 25% max.
- **Bonuses in seasons from 2026-27** are removed using the player's 2025-26 share of base pay, unless the signed total shows they are not included.
- **Extensions capped by the league-average-salary rule** are now flagged (Zubac, Caruso, Nembhard, Powell, Richardson).
- **Cap projected at signing** is in `config/cap_projections.csv`, with a link for each figure. It is filled for 222 of 242 extensions.

## Known limits

1. **170 deals have no price.** Most were signed late in a season or waived early.
2. **Max, minimum and capped-extension flags are inferred** from salary, cap and service time.
3. **Fanspo totals sometimes include bonuses or contain mistakes.** Rudy Gay's 2021 total ($18.6M) does not fit his salaries, so the salaries are used.
4. **13 deals still have an uncertain first-season salary**, flagged `salary_ambiguous`. 10 of them are minimum deals.
5. **Option types on signed deals are incomplete.** `option` is filled only where the Fanspo entry mentions one, so a blank does not mean there was no option.
6. **Excluded:** 139 two-way conversions, 75 deals waived before the season, and 13 with no salary found.

## Sources

- Signings: https://stats.nba.com/js/data/playermovement/NBA_Player_Movement.json
- Salaries, options, cap: https://github.com/gabriel1200/site_Data at commit `e61d4856ef` (scraped by its author from Spotrac and RealGM)
- Signed terms and decisions: https://fanspo.com player transaction pages, read 2026-12-28. Its robots file allows them. Its terms do not mention automated reading.
- Cap projections: Hoops Rumors and Bleacher Report, linked row by row in `config/cap_projections.csv`
