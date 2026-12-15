# Project structure

This describes the folders of the project as they are on disk and the order in which the scripts were run. The thesis (Annex I) uses the same names.

## Folders

```
TFM\
|-- README.md  PROJECT_STRUCTURE.md  requirements.txt  .gitignore
|-- thesis\                          LaTeX source
|   |-- TFM_Nora_Bolivar.tex         one main file, bibliography included
|   |-- images\                      figures used by the thesis
|   `-- images_template\             UOC class (TFUOC.cls), logos, licence images
|-- scripts\                         everything that was run, numbered by stage
|   |-- 01_audit\   02_checks\   03_processing\   04_training\
|   `-- lib\                         tfm_eval.py, tfm_groups.py (shared helpers)
|-- manifests\                       frozen inputs, small CSV files
|   |-- exclusions.csv
|   |-- cbis\     manifest.csv  abnormalities.csv
|   `-- tompei\   tompei_manifest.csv
|-- results\                         reports and small tables quoted in the thesis
|   |-- 01_audit\        cbis\  tompei\
|   |-- 02_checks\       age_density\  duplicates\{cbis,tompei}  pixel_range\{cbis,tompei}
|   |                    signatures\  size_features\
|   |-- 03_processing\   cbis\  tompei\  review\{blind,blind_key}
|   |-- 04_training\
|   |     environment.txt
|   |     b0\   runs_main  runs_controls  runs_bwc  runs_1152
|   |           summary_main  summary_controls  summary_bwc  summary_1152
|   |           paired  subgroups  probe  figures
|   |     b3\   runs_main  summary  paired  subgroups  figures  fp32  smoke
|   |           environment.txt
|   |     comparison\   backbones  finetune_b0  finetune_b3
|   `-- notebooks\       b0_final_execution.ipynb  b3_final_execution.ipynb
|-- data\                            not in git
|   |-- raw\             CBIS-DDSM and TOMPEI-CMMD exactly as downloaded, read-only
|   `-- processed\       cbis\ and tompei\ with arm_A\, arm_B\, processed_manifest.csv
|-- runs\                            smoke tests only, not in git
`-- venv\                            Python environment, not in git
```

Reports of the processing written before the reorganisation show `results\03_processing\final\...` and `results\04_training\runs_576_8seeds`. The files are the same, and Annex I explains the new names.

## In git and not in git

| In git | Not in git |
|---|---|
| `thesis/`, `scripts/`, `manifests/` | `data/`, `venv/`, `runs/` |
| the `.txt`, `.json` and small `.csv` reports of `results/` | images in `results/`, per-run `predictions*.csv`, `*.pt`, `*.npy`, `*.npz`, `smoke*` folders |
| `results/notebooks/` | LaTeX build files (`.aux`, `.log`, `.toc`, `.pdf`, ...) |

## Rules I followed

1. Raw data are read-only. Scripts take them as input and write somewhere else.
2. Manifests are the only input of processing and training. A change means a new file, never an edit of a frozen one. The only exception after the freeze is `exclusions.csv`, which lists the image excluded from both arms after the visual review, so that the manifests stay unchanged.
3. One run, one folder. Each text report stays with the files it describes.
4. Paths inside manifests are relative to a root given on the command line, so folders can move.

## Order of the scripts

Each row writes a text report with the command, the date and the library versions at the top.

| Stage | Script | Main outputs |
|---|---|---|
| Audit | `01_audit/audit_cbis_full.py` | `audit_report.txt`, `manifest.csv`, `abnormalities.csv` |
| | `01_audit/audit_tompei_clinical.py` | `tompei_clinical_report.txt`, `tompei_breasts.csv` |
| | `01_audit/audit_tompei.py` | `tompei_report.txt`, `tompei_polygons.csv` |
| | `01_audit/index_tompei_dicom.py` | `tompei_dicom_report.txt`, `tompei_images_index.csv` |
| | `01_audit/build_tompei_manifest.py` | `tompei_manifest_report.txt`, `tompei_manifest.csv` |
| Checks on raw data | `02_checks/check_duplicates.py`, `check_duplicate_pairs.py` | duplicate reports, `patient_pairs.csv` |
| | `02_checks/check_size_features.py` | size report, with and without the BWC-only images |
| | `02_checks/check_age_density_baseline.py` | `age_density_report.txt` |
| | `02_checks/check_pixel_range.py` | `pixel_range_report.txt` |
| Processing | `03_processing/process_dataset.py` (once per dataset) | `arm_A/`, `arm_B/`, `processed_manifest.csv`, `run_report.txt` |
| | `02_checks/check_processed_manifest.py` | quality report, `review_ids*.txt` |
| | `03_processing/make_blind_review.py`, then `score_blind_review.py` | `blind/review.html`, `blind_review_scores.txt` |
| | `02_checks/check_processed_signatures.py` | `signature_report.txt` |
| Training | `04_training/run_grid.py` (calls `train.py`) | one folder per run, `grid_log.txt` |
| Analysis | `summarise_runs.py`, `paired_analysis.py`, `subgroup_analysis.py` | summaries, paired tests, subgroup tables |
| | `probe_origin.py` | `probe_origin_report.txt` |
| | `compare_backbones.py`, `finetune_analysis.py`, `fp32_relation.py` | B3 against B0, fine-tuning change, repeated float32 batches |
| | `make_figures.py` | the figures of the Results chapter |

The commands of the analysis stage are in Annex I of the thesis.