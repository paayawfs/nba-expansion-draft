# Milestone 3: features and leakage tests

`data/processed/features.parquet` has one row for each of the 1,963 contracts. The price model reads 61 columns: 37 features, 12 of them kept for each of the last three seasons. The list is in `config/features.yaml`.

## Features

| Group | Features |
|---|---|
| Core, three separate seasons | minutes, share of games played, LEBRON offence and defence, points, rebounds, assists, steals, blocks and turnovers per 36 minutes, true shooting, playoff minutes |
| Last season only | on-ball time, potential assists, creation, roll-man and off-screen shares, screen assists, deflections, contested shots, box-outs, rim defence, DPM offence and defence |
| Profile | age, height, position, NBA seasons, years with team, same team |
| Contract history | previous salary as % of cap, a missing flag, waived in the last year |
| Team | win %, payroll as % of cap, average age by minutes, minutes at the player's position |
| Built but off | draft pick, undrafted, injury spells and days over three years with a missing flag |

There are no awards.

## Leakage rules

- Only seasons that ended before the signing date are used. A January signing sees last season, not the one under way.
- Playoff minutes and DPM are blank for deals signed before that season's playoffs ended.
- Length, options, guarantees and price of the deal being predicted are not features.
- For extensions, pay for the season under way counts as known, because the player is already under contract.

The main test deletes everything after a signing date from every source, rebuilds the features and requires the same values. It does this for one date per half-year and deal type. A second test removes a season the features do use, to prove the check can fail.

## Problems found and fixed

- **Fanspo season stats** stopped early in 2025-26 and were empty for 120 players. They were replaced by full NBA totals. A test now checks that each season's minutes add up.
- **Injury days** counted the summer after a playoff injury. They now stop when the season ends.
- **Sign-and-trades** used the old team. They now use the team that ends up with the player.
- **Wrong profiles:** Fanspo gave six players a namesake's profile. Their birth dates are now estimated from season age, so they can be off by several months.

## Limits

- **Injury log** ends on 12 January 2025. Injury spells and days are blank for all 2025 and 2026 signings, which are the test years, so these features were switched off in milestone 4. Share of games played still covers them.
- **No NBA stats** for 250 of the 1,793 priced deals, mostly rookies and players from abroad.
- **Hustle stats** start in 2016-17, so 2017 signings have one season of them.
- **LEBRON and DPM** are today's versions of past values. Their authors may have tuned them on later seasons, which these tests cannot detect.
- **Team win %** is estimated from the records of three regulars who stayed all season. Against every 2023-24 game the average error is 0.8 points and the largest is 3.0.
- **Position minutes** use each player's last team that season, so traded players count only there.
- **Last season's payroll** is used, not the payroll on signing day.
- **NBA ball-screen data** starts in 2025-26, too late to train on. Screen assists and pick-and-roll shares are used instead.

## Sources

- Season totals, hustle, tracking, LEBRON and DPM: `gabriel1200/player_sheets`, commit `e9ad058717`
- Play types, salaries, playoff minutes and game results: `gabriel1200/site_Data`, commit `e61d4856ef`
- Birth dates and teams by season: Fanspo player pages
- Injuries: two public transaction logs, 2010-2020 and 2016-2025
- databallr's terms forbid bulk copying, so nothing was taken from its site. The metrics it shows came from its author's public repositories.
