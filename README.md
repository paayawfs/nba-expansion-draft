# NBA Expansion Draft Protection Model

Predicts which eight players each NBA team would protect in an expansion draft, learning player value from real contracts.

**Status:** contracts table, features, price model, player potential and protection lists are built. See `reports/protection_lists.md`.

- `src/ingest`: contracts table from signings, salaries and signed terms
- `src/features`: one row of features per contract, using only what was known before signing
- `src/models`: price model and baseline
- `src/draft`: eligible players, predicted second contracts, learned weights and protection lists
- `config`: draft rules, feature list and hand-checked corrections
- `reports`: data audit, contract checks and feature checks, price model results

The data is not in this repository because it belongs to other sources. They are listed in `reports/`.

With the raw files in `data/raw`:

```bash
pip install -r requirements.txt
python -m src.ingest.fanspo
python -m src.ingest.contracts
python -m src.features.build
python -m src.models.price tune
python -m src.models.price test
python -m src.models.price explain
python -m src.ingest.options
python -m src.ingest.prospects
python -m src.draft.potential
python -m src.draft.second_contract
python -m src.draft.later
python -m src.draft.weights
python -m src.draft.injury
python -m src.draft.pool
python -m src.draft.protect
python -m src.draft.pool free_agents
python -m src.draft.protect free_agents
python -m pytest
```

On a Mac, XGBoost and LightGBM also need `brew install libomp`.
