# Player potential

Two models. The first predicts what share of the cap a player on a rookie deal gets on his second contract. The second predicts how any player's worth changes over the next four years, and is used for the later seasons of his contract.

## Second contracts

The model learns from 280 first-round picks drafted from 2013 to 2022. Each season on the rookie deal is matched with the contract the player signed next, as a share of the cap. **Players who never got a second contract count as zero**, so busts are included.

It reads points, rebounds, assists, steals and blocks, shooting, usage, minutes, age, draft pick, LEBRON, DPM, and how these changed since last season. The answer is the average of a simple linear model and LightGBM.

### Does it work?

It was tested after each season from 2020 to 2025, learning only from contracts already signed: 504 predictions for 184 players. The table shows the typical miss (root mean squared error) in points of cap.

| Predicts from | All | After year 1 | Year 2 | Year 3 | Year 4 |
|---|---|---|---|---|---|
| Draft position | 8.37 | 8.51 | 8.41 | 8.67 | 7.40 |
| Worth now | 6.97 | 10.11 | 6.31 | 5.40 | 5.14 |
| Worth now plus growth | 6.03 | 7.81 | 5.56 | 5.33 | 5.14 |
| Second-contract model | 5.63 | 7.48 | 5.34 | 4.83 | 4.41 |

It beats worth plus growth by 0.39 points (95% range 0.08 to 0.72). After one season it still misses by a lot.

### Highest predictions for players on rookie deals now

| Player | Production salary now | Predicted second contract | 2027-28 salary |
|---|---|---|---|
| Cooper Flagg, DAL | 24% | 35% | 9% |
| Kon Knueppel, CHA | 20% | 29% | 6% |
| Dylan Harper, SAS | 22% | 29% | 8% |
| Stephon Castle, SAS | 24% | 28% | 7% |
| Darryn Peterson, UTA | 10% | 23% | 8% |
| AJ Dybantsa, WAS | 11% | 23% | 9% |
| Darius Acuff, SAC | 11% | 22% | 5% |
| Cameron Boozer, MEM | 6% | 22% | 7% |
| Cedric Coward, MEM | 19% | 22% | 4% |
| VJ Edgecombe, PHI | 18% | 21% | 7% |
| Aday Mara, OKC | 8% | 19% | 3% |
| Yaxel Lendeborg, GSW | 13% | 19% | 4% |
| Caleb Wilson, CHI | 11% | 19% | 6% |
| Reed Sheppard, HOU | 10% | 17% | 8% |
| Keaton Wagler, LAC | 5% | 17% | 6% |

## Growth for everyone

This model learns from every player and season from 2014 to 2026. Tested on forecasts made after 2022 to 2025, with a yardstick fitted only on deals signed before June 2022:

| Forecast | All | Age 23 and under | Age 30 and over |
|---|---|---|---|
| No change | 5.07 | 5.60 | 5.76 |
| Average for his age | 4.57 | 5.27 | 4.36 |
| Basic inputs | 4.33 | 4.79 | 3.98 |
| Chosen inputs | 4.26 | 4.61 | 4.00 |
| Every input | 4.28 | 4.62 | 4.01 |

The chosen inputs are age, draft pick, minutes, current and past worth, 21 skill measures, year-over-year improvement, role and health. Wingspan, reach, weight and college stats were built and tested but left out, because they did not help. Draft pick probably covers most of what they say.

## Limits

- **Second contracts at the maximum are taken at face value**, so predictions for future stars are probably too low.
- **Only first-round picks get a second-contract prediction.** Second-rounders and undrafted players are judged on current worth.
- **Players drafted in 2023 are treated as past their rookie deals**, because their 2027-28 salary is a new contract, an extension or a qualifying offer.
- 31 of the 78 players have no finished NBA season, so their predictions rest on 30 to 34 team games, or on none at all.

## Sources

- Combine measurements: NBA.com through hoopR, collected in [ismayc/nba-season-data](https://github.com/ismayc/nba-season-data) at commit `b5b96b7`.
- College box scores and player links: [sportsdataverse-data](https://github.com/sportsdataverse/sportsdataverse-data), CC BY 4.0. The link file also holds NBA results; those columns are not used as inputs.
