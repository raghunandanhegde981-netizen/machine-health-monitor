# Machine Health Monitor

An AI-based predictive maintenance and machine health monitoring application for
industrial equipment. It is built with Python and Streamlit around the UCI
**AI4I 2020 Predictive Maintenance Dataset**.

> **Build status: Phase 6 of 12 complete.** Configurable risk engine, health
> statuses (Normal/Watch/Warning/Critical), failure-category output, plain-English
> explanations, and rule-based recommendations with full unit test coverage.

## Product summary

Machine Health Monitor is a **decision-support tool** for maintenance engineers,
plant supervisors, production managers, and industrial engineering students. The
finished application will:

- Estimate the probability of machine failure from operating parameters.
- Detect unusual combinations of operating conditions with Isolation Forest.
- Provide the most likely recorded failure category when the data supports it.
- Show the main factors associated with a model result.
- Recommend transparent, rule-based next actions.
- Support a batch CSV workflow and downloadable results.
- Store assessment and alert history in a local SQLite database.
- Present model metrics, limitations, and disclaimers clearly.

The planned inputs are air temperature, process temperature, rotational speed,
torque, tool wear, and product type. The planned models are a Random Forest
failure classifier and an Isolation Forest anomaly detector.

## What this project does not do

- It does not guarantee a failure or prevent one.
- It does not predict an exact failure date or remaining useful life.
- It does not use live sensors, vibration data, PLC, or SCADA integration.
- It does not shut down machines or create maintenance work orders automatically.
- It does not replace qualified maintenance professionals.
- It is not a safety-critical, certified, or production-security-certified system.
- It does not include paid APIs, cloud services, or required secrets.

## Technology stack

| Layer | Technology |
| --- | --- |
| Language | Python 3.11 (3.11.9 recommended) |
| Interface | Streamlit 1.39.0 |
| Data | pandas 2.2.3, NumPy 2.1.2 |
| Machine learning | scikit-learn 1.5.2 |
| Charts | Plotly 5.24.1 |
| Model storage | joblib 1.4.2 |
| History storage | SQLite (Python standard library) |
| Testing | pytest 8.3.3 |
| Configuration/logging | Python standard library |

No environment variables or API keys are required.

## Current project structure (Phase 2)

```text
miniproject/
├── app/
│   ├── __init__.py
│   ├── config.py
│   ├── streamlit_app.py
│   ├── ui_components.py
│   └── pages/                  # page modules added in Phase 8
├── data/
│   ├── README.md
│   ├── raw/
│   │   └── ai4i2020.csv        # downloaded and validated locally
│   └── processed/
├── models/
│   ├── failure_model.joblib          # generated in Phase 4
│   ├── anomaly_model.joblib          # generated in Phase 5
│   ├── anomaly_metadata.json         # generated in Phase 5
│   ├── preprocessing_transformer.joblib
│   ├── model_metadata.json
│   └── feature_metadata.json
├── notebooks/
├── reports/
│   ├── model_metrics.json            # generated in Phase 4
│   └── confusion_matrix.png          # generated in Phase 4
├── scripts/
│   ├── download_dataset.py
│   └── train_all_models.py
├── src/
│   ├── __init__.py
│   ├── data_loader.py
│   ├── logging_config.py
│   ├── preprocessing.py
│   └── train_failure_model.py
├── tests/
│   ├── __init__.py
│   ├── test_data_loader.py
│   ├── test_preprocessing.py
│   ├── test_prediction.py
│   └── test_project_setup.py
├── .gitignore
├── .streamlit/config.toml
├── README.md
├── requirements.txt
└── run_app.bat
```

The project is built directly inside this `miniproject` folder. The remaining
service modules, pages, scripts, and reports listed in the full specification are
added phase by phase. Empty or ignored artifacts are intentional at this stage.
The dataset file is excluded from Git because it is downloaded locally.

## Requirements

- Windows 10 or 11 with PowerShell.
- A 64-bit Python 3.11 installation.
- A modern browser (Edge, Chrome, or Firefox).
- Internet access for the first dependency installation and the dataset download.
- About 300–500 MB of free disk space for the environment and packages.

## 1. Install Python 3.11

1. Open https://www.python.org/downloads/release/python-3119/ in a browser.
2. Download the **Windows installer (64-bit)**.
3. Run the installer.
4. Tick **Add python.exe to PATH**.
5. Choose **Install Now** and finish the installation.
6. Close every PowerShell window, then open a new one.
7. Check the installation:

```powershell
py -3.11 --version
```

Expected:

```text
Python 3.11.9
```

If `py` is not recognized, try:

```powershell
python --version
```

If that command shows Python 3.11.x, use `python` in place of `py -3.11` for the
commands below. If it shows a different version, reinstall Python 3.11 and make
sure the PATH option is enabled.

## 2. Open the project folder

Open PowerShell and run:

```powershell
Set-Location -LiteralPath "C:\Users\raghu\OneDrive\Desktop\RaghuSH\mainone\miniproject"
Get-ChildItem
```

Expected: you see `app`, `data`, `models`, `src`, `tests`, `README.md`, and
`requirements.txt`.

## 3. Create the virtual environment

```powershell
py -3.11 -m venv .venv
```

This creates a private Python environment in `.venv`. It does not change other
Python projects on the computer. Expected: the command finishes with no error.

## 4. Activate the environment

```powershell
.\.venv\Scripts\Activate.ps1
```

Expected: the prompt starts with `(.venv)`.

If PowerShell reports that running scripts is disabled, allow local scripts for
this PowerShell window only:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

This does not require administrator rights and only affects the current window.
If you cannot change the policy, skip activation and use the direct path shown
in the next section.

## 5. Install dependencies

With the environment activated:

```powershell
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Expected at the end:

```text
Successfully installed ...
```

If activation is not possible, use the environment's Python directly:

```powershell
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## 6. Download and validate the dataset

With the environment activated, run:

```powershell
python scripts\download_dataset.py
```

The helper downloads the official UCI ZIP archive, extracts only
`ai4i2020.csv`, validates its schema and targets, and installs it at:

```text
data\raw\ai4i2020.csv
```

Expected output includes:

```text
Dataset installed: data\raw\ai4i2020.csv
Records: 10,000 | Columns: 14 | Recorded failures: 339 (3.39%)
The file was schema-validated. No synthetic data was created.
```

The download is idempotent: if a valid file already exists, the helper reports it
instead of downloading again. To deliberately replace an existing file after a
new validated download:

```powershell
python scripts\download_dataset.py --force
```

If the download is unavailable, use the official page and save the CSV manually:

https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset

Keep the original column names. The application still starts without the
dataset, but it shows a clear missing-dataset state. See
[data/README.md](data/README.md) for full dataset rules.

## 7. Start the application

With the environment activated:

```powershell
python -m streamlit run app\streamlit_app.py
```

Or without activation:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app\streamlit_app.py
```

Expected output includes:

```text
You can now view your Streamlit app in your browser.
Local URL: http://localhost:8501
```

The browser should open automatically. If it does not, open
http://localhost:8501 manually. Stop the server with **Ctrl+C** in PowerShell.

You can also double-click `run_app.bat`, provided the `.venv` folder exists.

## Expected Phase 2 screen

- A light industrial workspace with a sidebar product name and description.
- A header marked **Phase 2 · Data layer**.
- A green foundation banner when Python, packages, and folders are ready.
- Environment cards for Python runtime, core libraries, and project folders.
- A **Validated** dataset card after successful loading.
- Dataset metric cards for records, recorded failure rate, missing cells, and
  duplicate rows removed.
- An **informational** explanation of overlapping failure-mode labels.
- A detailed dataset expander with numeric ranges, failure-mode counts, a missing
  values check, and the first 8 real records.
- Models show **Not trained yet** and history shows **Not initialized yet**;
  these are expected in Phase 2.
- No machine assessment or fabricated prediction is displayed.
- A decision-support disclaimer at the bottom.

If a card says **Action needed**, use the guidance on the card and the
troubleshooting section below.

## Dataset behavior in this phase

- `Machine failure` is the primary binary target.
- The failure-mode columns are informational category evidence, not a replacement
  for the primary target.
- The official data has 9 failure records without a recorded mode, 18 non-failure
  records with a mode, and 24 records with multiple modes. The interface reports
  this instead of hiding it.
- Missing feature values are reported and kept for the preprocessing phase; they
  are not silently imputed at load time.
- Only fully identical duplicate rows are removed automatically. Rows with the
  same sensor inputs but different identifiers are kept because they can be
  separate observations.
- Identifier columns are documented as excluded from model features in later
  phases. Target columns cannot be inputs.
- No fake training data is created anywhere in this project.

## Run the tests

```powershell
python -m pytest -q
```

Expected: `44 passed` when the dataset and trained models are present. Integration
checks are skipped automatically if the dataset or model artifacts are absent.

## Preprocessing behavior in this phase

- **Identifiers excluded:** `UDI` and `Product ID` are documented identifiers and
  are never used as model inputs.
- **Binary target:** `Machine failure` (0 = no failure, 1 = failure) is the
  primary supervised target. It is kept strictly separate from input features.
- **Failure-category rule:** When `Machine failure == 1` and several failure-mode
  flags (TWF, HDF, PWF, OSF, RNF) are active, the first active flag in priority
  order TWF → HDF → PWF → OSF → RNF is selected. When `Machine failure == 1`
  but no mode flag is active, the category is "Unspecified failure". When
  `Machine failure == 0`, the category is "No failure". This rule is documented
  and deterministic; it is not presented as objectively correct.
- **Leak prevention:** Target and failure-mode columns are asserted to be absent
  from inputs before fitting and transforming.
- **Preprocessing pipeline:** Numerical inputs pass through unchanged; `Type` is
  one-hot encoded with unknown categories ignored. The fitted transformer and
  feature metadata are saved to `models/preprocessing_transformer.joblib` and
  `models/feature_metadata.json` so training and inference use identical logic.
- **Input-range metadata:** Min, max, and median for each numerical input are
  saved from training data and used later to warn when entered values fall
  outside the training distribution.

## Supervised model behavior in this phase

- **Model:** Random Forest classifier (`RandomForestClassifier`) predicting binary
  `Machine failure` (0 = no failure, 1 = failure).
- **Reproducibility:** Fixed random seed `42` used for training, splitting, and
  preprocessing.
- **Split:** Stratified train-test split (80% train / 20% test), preserving the
  rare failure class in both folds.
- **Class imbalance:** `class_weight="balanced"` so the model prioritises recall
  (catching failures) over raw accuracy.
- **Preprocessing:** Fitted on training data only. Numerical inputs pass through;
  `Type` is one-hot encoded. The fitted transformer and feature metadata are saved
  to `models/preprocessing_transformer.joblib` and
  `models/feature_metadata.json`.
- **Leak prevention:** Identifier columns (`UDI`, `Product ID`), the target, and
  failure-mode columns are asserted absent from model inputs before fitting and
  transforming.
- **Metrics (saved to `reports/model_metrics.json`):**
  - Precision, recall, F1-score
  - ROC-AUC and PR-AUC
  - Confusion matrix (true/false positives/negatives)
- **Visual:** Confusion-matrix PNG saved to `reports/confusion_matrix.png`.
- **Metadata:** Training date, dataset source, train/test record counts, target
  distribution, feature columns, encoded feature names, input ranges, product
  types, class weight, and artifact paths are saved to
  `models/model_metadata.json`.

## Anomaly detection behavior in this phase

- **Model:** Isolation Forest (`IsolationForest`) for unsupervised anomaly
  detection on the same five numerical inputs plus one-hot-encoded product type.
- **Contamination:** Application default of 0.05 (5% expected outliers), stored
  in one place (`src/anomaly_detection.py`). This is a product setting, not a
  universal industrial standard.
- **Output separation:** The anomaly score is explicitly NOT a failure
  probability. It measures how much an observation deviates from normal
  operating patterns.
- **Anomaly labels:**
  - "No significant anomaly detected" — within normal operating bands.
  - "Unusual operating condition detected" — moderately deviant.
  - "Severe abnormality detected" — strongly deviant.
- **Bands:** Calibrated from training decision-function quantiles; stored in
  `models/anomaly_metadata.json` along with contamination, training stats, and
  a clear note that the output is not a failure probability.
- **Artifacts:** `models/anomaly_model.joblib` and
  `models/anomaly_metadata.json`.

## Risk engine behavior in this phase

- **Risk thresholds:** Stored in one place (`src/risk_engine.py`) as application
  defaults, not universal industrial standards:
  - Low: failure risk < 20%
  - Moderate: 20% to below 50%
  - High: 50% to below 75%
  - Critical: 75% or above
- **Health-status logic:**
  - Normal: low risk AND no significant anomaly
  - Watch: moderate risk OR unusual operating condition
  - Warning: high risk OR repeated abnormal indicators
  - Critical: critical risk OR severe anomaly
- **Every valid assessment receives a health status.**
- **Every Warning or Critical result receives a recommendation.**
- Normal records do not receive unnecessary alarming recommendations.
- **Recommendations:** Rule-based suggestions (tool replacement, cooling
  inspection, mechanical load check, maintenance scheduling, sensor verification,
  load reduction, planned work order). Clearly labelled as suggestions, not
  automatic commands.
- **Explanations:** Plain-English text identifying main model-associated factors,
  input-range warnings, failure category, and a decision-support disclaimer.
- **Failure category:** Derived from the documented deterministic rule
  (TWF → HDF → PWF → OSF → RNF priority for multi-mode records; "Unspecified
  failure" when no mode is recorded; "No failure" when target is 0).

## Retraining the models

With the virtual environment active:

```powershell
python scripts\train_all_models.py
```

This regenerates the failure model, preprocessing artifacts, metrics, metadata,
and confusion matrix. Anomaly-model training is included in the same command.

## Health-check and data states

| State | Where it appears |
| --- | --- |
| Loading | Spinner while local checks run |
| Success | Green foundation banner, **Ready** environment cards, and **Validated** dataset |
| Empty | **No machine assessments yet** panel |
| Permission/startup error | Red **Action needed** card and setup banner |
| Dataset missing | **Dataset not added yet** banner with download command |
| Dataset invalid | **Dataset validation needs attention** warning with corrective guidance |
| Models missing | **Not trained yet** model card |
| Database not initialized | **Not initialized yet** history card |
| Unexpected startup error | Friendly error message; technical details go to `logs\app.log` |

## Troubleshooting

### `Activate.ps1` is blocked

Run this in the same PowerShell window, then activate again:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

Alternatively, avoid activation entirely:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app\streamlit_app.py
```

### `py` is not recognized

Install Python 3.11 from python.org with the PATH option, then reopen PowerShell.
Try `python --version`; it must report 3.11.x for this project.

### `streamlit` is not recognized

Use the module form:

```powershell
python -m streamlit run app\streamlit_app.py
```

If the environment is not active:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app\streamlit_app.py
```

### Installation fails

Confirm the environment uses Python 3.11:

```powershell
python --version
```

If it does not, delete and recreate `.venv` with Python 3.11:

```powershell
deactivate
Remove-Item -Recurse -Force .venv
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### Port 8501 is already in use

```powershell
python -m streamlit run app\streamlit_app.py --server.port 8502
```

Then open http://localhost:8502.

### The app shows a setup card that needs attention

Read the card's instruction. Open `logs\app.log` for the technical record. Do not
share uploaded company data or secrets in logs or screenshots. In Phase 2, models
and the database are expected to be missing; an invalid dataset card is not
expected and should be corrected.

### The dataset is missing or invalid

Use the safe helper:

```powershell
python scripts\download_dataset.py
```

For an existing but malformed file:

```powershell
python scripts\download_dataset.py --force
```

The `--force` option replaces the old file only after a new download passes
validation. If the server is unavailable, download from the UCI page and save
the original CSV as `data\raw\ai4i2020.csv`:

https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset

Common causes of validation errors:

- Column names were renamed or edited.
- The CSV was saved with a different delimiter.
- The file is empty, truncated, or not the AI4I dataset.
- Product type values outside `L`, `M`, or `H` were introduced.
- Target or failure-mode columns contain values other than 0 and 1.
- The file is open in Excel and locked during replacement.

### OneDrive file-locking problems

The project currently lives inside OneDrive. If package installation or model
files fail because of sync locks, pause OneDrive sync temporarily, or move the
folder to a local path such as `C:\Projects\miniproject` and recreate `.venv`
there. The paths in this README must then be updated.

### Clean reinstall

From PowerShell in the project folder:

```powershell
deactivate
Remove-Item -Recurse -Force .venv
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Roadmap

| Phase | Scope |
| --- | --- |
| 1 | Project setup and health-check shell — **complete** |
| 2 | Dataset loader, validation, summaries, and documentation — **complete** |
| 3 | Preprocessing, targets, leak prevention, input metadata — **complete** |
| 4 | Random Forest failure-risk training and metrics — **complete** |
| 5 | Isolation Forest anomaly detection — **complete** |
| 6 | Risk engine, health statuses, and recommendations — **complete** |
| 7 | SQLite history and alert state |
| 8 | Full Streamlit interface and responsive navigation |
| 9 | End-to-end integration, batch download, and alerts |
| 10 | Automated tests and failure-case hardening |
| 11 | UX polish and complete documentation |
| 12 | Deployment preparation and final launch checklist |

## Responsible use

This is an educational and decision-support prototype. Model output describes
patterns learned from a historical, simulated dataset. It is not proof of a
cause, a guarantee of failure, a failure-time forecast, or remaining useful
life. Maintenance decisions remain the responsibility of qualified personnel.
