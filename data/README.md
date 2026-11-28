# Dataset notes

## Required file

Place the UCI **AI4I 2020 Predictive Maintenance Dataset** CSV here:

```text
data/raw/ai4i2020.csv
```

The expected header and column names are listed below. Do not rename them.

## Recommended download

From the project root, with the virtual environment active:

```powershell
python scripts\download_dataset.py
```

The helper:

- Downloads the official UCI ZIP archive.
- Reads only the expected `ai4i2020.csv` member, without extracting arbitrary paths.
- Enforces file-size limits.
- Validates the schema, target domains, and product types before installing.
- Writes atomically to `data/raw/ai4i2020.csv`.
- Never generates or substitutes synthetic rows.

If a valid dataset already exists, the helper reports it instead of downloading
again. To replace an existing file deliberately after a fresh validated download:

```powershell
python scripts\download_dataset.py --force
```

Manual source:

https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset

## Dataset at a glance

The official file used by this project contains:

- 10,000 records and 14 columns.
- 339 records labelled `Machine failure = 1` (3.39%).
- No missing values.
- No fully identical duplicate rows.
- Product types: 6,000 `L`, 2,997 `M`, and 1,003 `H`.
- 24 records with more than one failure-mode flag.

These values are validated by the automated tests.

## Loading and validation rules

- **Required columns:** All 14 columns listed below must be present with exact names.
- **Unexpected columns:** Reported in the interface but do not stop loading. They
  are excluded from required-field checks and will not be used as model inputs.
- **Primary target:** `Machine failure` is the binary supervised target.
- **Target domain:** `Machine failure` and all five failure-mode columns must be
  numeric and contain only 0 or 1. Both failure classes must be present.
- **Product type:** `Type` must contain only `L`, `M`, or `H`.
- **Numeric fields:** The five operating measurements must be numeric. Missing
  measurement values are reported, not silently imputed at load time. Imputation
  belongs to the preprocessing pipeline in a later phase.
- **Exact duplicates:** Fully identical rows are removed by the loader, with the
  count reported. Rows with identical sensor values but different identifiers are
  kept because they may represent separate machine observations.
- **Missing file or malformed schema:** The application shows an actionable error
  instead of crashing or substituting data.

## Expected columns

| Column | Role |
| --- | --- |
| `UDI` | Row identifier; excluded from model inputs |
| `Product ID` | Product identifier; excluded from model inputs |
| `Type` | Product quality variant (`L`, `M`, or `H`) |
| `Air temperature [K]` | Numerical input |
| `Process temperature [K]` | Numerical input |
| `Rotational speed [rpm]` | Numerical input |
| `Torque [Nm]` | Numerical input |
| `Tool wear [min]` | Numerical input |
| `Machine failure` | Primary binary failure target |
| `TWF` | Tool wear failure flag; failure-mode information |
| `HDF` | Heat dissipation failure flag; failure-mode information |
| `PWF` | Power failure flag; failure-mode information |
| `OSF` | Overstrain failure flag; failure-mode information |
| `RNF` | Random failure flag; failure-mode information |

## Failure-label transparency

Failure-mode flags overlap and do not align perfectly with the primary binary
label in the official data:

- 9 records have `Machine failure = 1` but no failure-mode flag.
- 18 records have `Machine failure = 0` but at least one failure-mode flag.
- 24 records have more than one active failure-mode flag.

The binary `Machine failure` column remains the authoritative supervised target.
Failure-mode columns are informational category evidence. A deterministic,
documented rule for choosing a single category will be implemented during target
preparation. The application will not claim that this category is objectively
perfect for records with overlapping or missing labels.

## Source and attribution

The AI4I 2020 Predictive Maintenance Dataset was created by Stephan Matzka and
is distributed by the UCI Machine Learning Repository under CC BY 4.0.

Suggested citation:

> Matzka, S. (2020). AI4I 2020 Predictive Maintenance Dataset [Dataset]. UCI
> Machine Learning Repository. https://doi.org/10.24432/C5HS5C

## Privacy and safety

- The official dataset contains simulated industrial machine records, not personal data.
- This application is a decision-support prototype, not a certified maintenance
  or safety system.
- Never place confidential company data in this public project folder.
