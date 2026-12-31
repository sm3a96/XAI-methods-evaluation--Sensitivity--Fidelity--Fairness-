# Beyond Black-Box Detection: A Three-Dimensional Framework for Evaluating Explainable AI in Network Intrusion Detection Systems

This repository holds the code and the result files of the paper. We evaluate SHAP and LIME on network intrusion detectors along three dimensions.

![Framework overview](Models/Framwork_1.png)

| Dimension | Question | Metrics |
|---|---|---|
| **Sensitivity** | Does the explanation stay stable under small input noise? | MAD, cosine similarity (CS), standard deviation |
| **Explanation robustness** | Does it stay unchanged when an operationally irrelevant feature is altered? | MAD, CS |
| **Fidelity** | How closely does the local surrogate reproduce the detector's probabilities? | Neighborhood fidelity, distributional fidelity, total variation, KL divergence |

Detectors: Logistic Regression, Decision Tree, Random Forest and XGBoost. Datasets: CICIDS-2017 and SIMARGL-2022.

## Main results

- SHAP has the higher mean CS on all eight model-dataset cells under input noise, averaged over the classes, and in all 32 feature tests of explanation robustness.
- LIME is the closer local surrogate on six of the eight cells. The two exceptions are the linear detectors, where the methods are almost equal.
- On CICIDS-2017, Random Forest and XGBoost rank Destination Port first in permutation importance, so whether a feature is irrelevant has to be measured on each detector.

## Layout

| Folder | Content |
|---|---|
| `experiments/scripts` | the scripts behind every table and result figure |
| `experiments/data` | dataset cleaning, balancing and the seed-42 split |
| `experiments/results` | the result files, most of them per instance |
| `experiments/tables` | rows of the tables that average over several data splits |
| `Models`, `XAI_Methods`, `XAI_Evaluation_Metrices` | the original notebooks and metric code |

`XAI_Evaluation_Metrices/Fidelity.py` is the original fidelity protocol. The paper shows why it cannot register disagreement with the detector; use `experiments/scripts/Fidelity_corrected.py`.

## Scripts

| Script | Result |
|---|---|
| `run_model_performance.py` | detector performance |
| `run_all_axes.py`, `run_xgb_sens_robust.py` | sensitivity and explanation robustness |
| `run_xgb_sigma_sweep.py` | XGBoost sensitivity at several noise levels |
| `run_threshold_calibration.py` | agreement between two explanations of the same instance |
| `rev_run.py`, `rev_core.py`, `rev_checks.py`, `rev_summary.py`, `rev_split_dp.py` | five data splits, realistic noise, class changes, floors, results per class |
| `rev_data.py`, `rev_release_counts.py`, `rev_overlap.py` | data preparation, record counts, records in both training and test |
| `rev_without_id_fields.py` | SIMARGL-2022 with and without the identifier fields |
| `rev_extra.py` | LIME variants |
| `rev_average.py` | fidelity of the average detector output, compared with LIME |
| `rev_validity.py` | functions with known gradients |
| `run_feature_relevance.py` | measured feature relevance |
| `run_fidelity_correction.py`, `run_fidelity_paired.py` | neighborhood and distributional fidelity |
| `run_fidelity_grid.py` | fidelity parameter grid |
| `run_df_floor_and_signs.py` | instances at the lower limit of distributional fidelity, sign counts |
| `run_df_legacy_range.py`, `check_xgb_config.py` | range of the cross-entropy measure, XGBoost learning rate |
| `make_floats.py`, `rev_r2_tables.py`, `make_figures.py` | tables and figures from the result files |
| `check_consistency.py`, `check_prose_numbers.py`, `check_claims.py` | tables, numbers and win counts of the paper against the result files |

## Running

Python 3.10 with the packages in `requirements.txt`.

```
pip install -r requirements.txt
cd experiments/scripts
python make_floats.py        # tables, from the stored result files
python make_figures.py       # figures, from the stored result files
```

To run the experiments, download the two datasets, set `IDS_DATA` to the folder that holds them, and start for example

```
export IDS_DATA=/path/to/datasets
python rev_data.py cicids       # cleans the data once; the rev_ scripts read the result
python rev_data.py simargl
python run_model_performance.py --dataset simargl
```

The folder needs `CICIDS2017_combined_dataset.csv` (the CICIDS-2017 flow files joined into one), `Simargelpreprocessed_dataset_with_original_labels.csv` (the normal, denial-of-service and malware records of SIMARGL-2022 with standardized numeric fields) and `Simargl2022/` (the released SIMARGL-2022 files).

The three check scripts read the LaTeX source of the paper, which is not part of this repository. Set `MANUSCRIPT` to its path to run them.

## Authors

Ismail Bibers and Mustafa Abdallah, Purdue University

## License

This project is licensed under the MIT License.
