# Unit-level CO2 model and station re-dispatch code

Hourly CO2 model of generating units and re-dispatch of the committed units inside each power station to cut emissions. A physics-residual stacked model predicts hourly unit CO2 mass, and an exact potential-game re-dispatch, with a response-calibrated knee rule, reallocates station output among committed units. The data are hourly continuous emissions monitoring records with station weather.

## Scope of this repository

This repository holds the code of the method, the comparison methods and the evaluation, with the split,
protocol and settings files that the scripts read. It does not hold the input data, run outputs, figures or tables.

## Repository layout

| Path | Contents |
|---|---|
| `src/ecr/` | Acquisition of the pinned public sources, cohort definition, features, weather, validation and run logs |
| `config/protocol.yaml` | Sources, cohort rules and settings |
| `pipeline/01_acquire.py`, `02_build_cohort.py`, `03_build_dataset.py`, `run_after_acquire.py` | Data acquisition and dataset build |
| `pipeline_ci_si1/01_cohort_and_entropy_features.py`, `01b_measurement_code_share.py` | Cohort profile, information-theoretic features and measurement-code shares |
| `pipeline_ci_si1/02_pillar1_digital_twin_sota.py` | Hourly unit CO2 model |
| `pipeline_ci_si1/03_pillar2_potential_game_morl_dispatch.py`, `03b_scorer_backtest.py`, `03e_calibrated_knee_dispatch.py` | Potential-game re-dispatch, back-test of the emission scorers and the calibrated knee rule |

## Environment

The code was run with Python 3.13 on Windows 11. Install the packages with

```
python -m pip install -r requirements.txt
```

The versions in `requirements.txt` are those of the Python environment the code was run in.

## Input data

The input data are public and are not redistributed here. Place them as follows.

- Hourly CEMS emissions from the PUDL data release and NOAA ISD-Lite station weather, both downloaded by `pipeline/01_acquire.py` (sources in `config/protocol.yaml` and `src/ecr/acquire.py`).

## Running the code

```
python pipeline/01_acquire.py
python pipeline/run_after_acquire.py   (runs 02 and 03)
python pipeline_ci_si1/01_cohort_and_entropy_features.py
python pipeline_ci_si1/01b_measurement_code_share.py
python pipeline_ci_si1/02_pillar1_digital_twin_sota.py
python pipeline_ci_si1/03_pillar2_potential_game_morl_dispatch.py
python pipeline_ci_si1/03b_scorer_backtest.py
python pipeline_ci_si1/03e_calibrated_knee_dispatch.py
```

Run every command from the repository root. The full hourly record is several gigabytes.
