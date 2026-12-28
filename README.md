# NBA Expansion Draft Protection Model

Predicts which eight players each NBA team would protect in an expansion draft, learning player value from real contracts.

**Status:** contracts table and features are built. The price model is next.

- `src/ingest`: contracts table from signings, salaries and signed terms
- `src/features`: one row of features per contract, using only what was known before signing
- `config`: feature list and hand-checked corrections
- `reports`: data audit, contract checks and feature checks

The data is not in this repository because it belongs to other sources. They are listed in `reports/`.

With the raw files in `data/raw`:

```bash
pip install -r requirements.txt
python -m src.ingest.fanspo
python -m src.ingest.contracts
python -m src.features.build
python -m pytest
```
