# Classification of breast tumours in mammography

Code, manifests and text reports behind my MSc thesis in Data Science (UOC): a cross-dataset study of benign against malignant classification on two public mammography datasets, CBIS-DDSM and CMMD1 (TOMPEI release). The question is how much a model loses when it is tested on the other dataset, and how much of that loss a common image processing step removes.

Nora Bolivar López. Universitat Oberta de Catalunya, Master in Data Science, 2026-2027.

## What is here, and what is not

Here: the LaTeX source of the thesis, every script I ran, the frozen manifests the scripts read, and the text reports they wrote. Each number in the thesis was copied from one of those reports, and each report starts with the command that made it, the date and the library versions.

Not here: the images, the processed PNGs, the trained networks (`model_best.pt`) and the per-run prediction files. They are too large, and the dataset licences are easier to respect if the repository holds no image. Section "Getting the data" explains where to get them.

The repository is a record of the work, not a package to install. The audits and the processing run on a laptop, and the training ran in Kaggle notebooks on one Tesla T4. If you rerun it, expect small differences in the AUC-ROC (in my repeatability check the same seed moved the AUC-ROC by up to 0.03 internally and 0.05 externally) because the GPU is not deterministic.

## A short tour

| Folder | What it holds |
|---|---|
| `thesis/` | `TFM_Nora_Bolivar.tex`, the figures, and the UOC template |
| `scripts/` | The Python scripts, numbered by stage: `01_audit`, `02_checks`, `03_processing`, `04_training`, and `lib` for shared helpers |
| `manifests/` | The frozen inputs of processing and training: one CSV per dataset and `exclusions.csv` |
| `results/` | The text reports and the small tables the thesis quotes, in the same four stages, plus `notebooks/` with the two Kaggle notebooks of the final executions |

`PROJECT_STRUCTURE.md` has the full tree and the order in which the scripts were run.

## Getting the data

Both datasets are on The Cancer Imaging Archive (TCIA) and are free to use under its data-usage policy:

* CBIS-DDSM, licence CC BY 3.0 (scanned film, United States).
* CMMD and its TOMPEI release, licence CC BY 4.0 (digital, China). Only CMMD1 has benign and malignant labels. CMMD2 is malignant only, and I used it for 16 images with known reversed laterality, to check the orientation of the images.

Put the downloads under `data/raw/` (read-only) and give the folders to the scripts with `--dicom-root` and `--csv-dir`. Nothing writes into `data/raw`.

## Running it

Audits and processing:

```powershell
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

Then follow the stages in `PROJECT_STRUCTURE.md`. Every script has a header that says what it reads, what it writes and gives an example command. Annex I of the thesis lists the exact commands I used for the analysis of the experiments.

Training: the notebooks in `results/notebooks/` call `scripts/04_training/run_grid.py` over the grid of runs. The environment of the final executions (Python 3.13.16, PyTorch 2.11.0, one Tesla T4) is in `results/04_training/environment.txt`. The audits ran with Python 3.11.9 on the laptop.

## Building the thesis

```powershell
cd thesis
pdflatex TFM_Nora_Bolivar.tex
pdflatex TFM_Nora_Bolivar.tex
```
The bibliography is written inside the `.tex`, so BibTeX is not needed. Keep `images/` and `images_template/` next to the `.tex`. A few overfull box warnings come from the UOC cover macro and do not affect the output.

## Things worth knowing before you trust a number

* Two executions are not reported: the first EfficientNet-B0 run (seeds 0 to 2) and the first EfficientNet-B3 run, which stopped with `Input contains NaN` because some outputs overflowed in 16 bits. The training function was changed to repeat such batches in 32 bits, and the whole B3 grid was run again. The B0 results come from the version before that change. Annex G of the thesis has the details.
* Some EfficientNet-B0 reports show folder names from before I reorganised `results/` (for example `runs_576_8seeds`, now `b0/runs_main`). The numbers are the same.
* The sensitivity at 90% specificity uses a threshold chosen on the same set it is measured on, so it is optimistic. The thesis says so where it uses it.
* With eight seeds the smallest p-value of the exact sign-flip test is 0.0078. With three seeds (the secondary protocol) it is 0.25, so those comparisons are descriptive.
* There is no clinical claim in the thesis. The model is a research baseline.

## Licence

The thesis text and figures are released under CC BY, as set in the UOC template (`\licenc{ccBy}`).