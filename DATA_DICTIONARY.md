# Data dictionary
CSV headers and representative values are shown below. IDs are join keys, not predictive features. Numeric zeros are observed zero, not missing data. Dates are ISO format; currency is fictional USD. Multi-value fields use |.

## texts
- `text_id`: e.g. `T001`
- `group_id`: e.g. `positive_0`
- `text`: e.g. `The new update is useful.`
- `label`: e.g. `positive`
- `split`: e.g. `train`

See README for target, units, split and leakage rules.
