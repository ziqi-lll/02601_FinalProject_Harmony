# Reimplementing Harmony2 in Python

**02-601 Programming for Scientists | Fall 2026**  
Carnegie Mellon University

**Authors:** Ziqi Liu and Zhe Zhang

## 1. Project overview

This project reimplements Harmony2 in Python to correct batch effects in single-cell RNA sequencing(scRNA-seq) data.

Our goal is to understand how Harmony2 works by implementing its main algorithmic steps, including soft clustering, diversity penalties, and weighted ridge regression.

We compare our implementation with harmony 2.1.0 using real and simulated datasets. We evaluate batch mixing, biological variation preservation, numerical agreement, and computational performance.

## 2. Repository Structure

| File | Description |
|---|---|
| `main.py` | Runs the complete analysis pipeline. |
| `preprocessing.py` | Performs quality control, filtering, normalization, feature selection, and PCA. |
| `harmony.py` | Implements the Harmony2 algorithm. |
| `evaluation.py` | Performs simulations, benchmarking, performance evaluation, and visualization. |
| `data/` | Contains input datasets and data source information. |
| `results/` | Contains generated figures and evaluation metrics. |
| `requirements.txt` | Lists the required Python packages and versions. |
| `Documentation.pdf` | Provides detailed methods, results, and limitations. |

## 3. Installation

This project was tested on macOS using Python 3.13.9.

### Download the Repository

Download and extract the ZIP file from GitHub or clone the repository using the following commands.

```bash
git clone https://github.com/ziqi-lll/02601_FinalProject_Harmony.git
cd 02601_FinalProject_Harmony
```

### Create a Virtual Environment

We recommend using a virtual environment to avoid package version conflicts.

For macOS or Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

For Windows PowerShell:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### Install Dependencies

Run the following command from the project directory.

```bash
python -m pip install -r requirements.txt
```

The required packages include NumPy, pandas, SciPy, Matplotlib, scikit-learn, AnnData, umap-learn, harmonypy, and threadpoolctl.

The specific package versions are listed in `requirements.txt`.

## 4. Input Data

### Real Data

This project uses human liver scRNA-seq data from the HuBMAP Data Portal.

The original dataset contains 7,916 cells and 60,286 genes from five source datasets.

The following files are included in the `data/` folder.

- `LV_raw.h5ad`: Raw gene expression data and cell metadata.
- `human_mt_gene_ids.txt`: Human mitochondrial gene IDs used for quality control.

No additional data downloads are required.

For more information about the data sources, see the [Data README](data/README.md).

### Simulated Data

We generate simulated datasets to evaluate Harmony2 under different batch effect strengths and cell type distributions.

Each simulated dataset contains 900 cells, three cell types, three batches, and 12 dimensions.

| Experiment | Batch Strength | Cell Type Composition |
|---|---:|---|
| No Effect | 0 | Balanced |
| Weak | 0.5 | Balanced |
| Original | 1 | Balanced |
| Strong | 2 | Balanced |
| Unbalanced | 1 | Unbalanced |

All simulated datasets are generated automatically during execution.

## 5. How to Run

Open a terminal in the project directory and run:

```bash
python main.py
```

The program automatically performs the following six steps:

1. Input quality control.
2. Data preprocessing and PCA.
3. Harmony2 batch correction and runtime benchmarking.
4. Numerical agreement and batch mixing evaluation.
5. UMAP visualization and performance comparison.
6. Controlled simulation experiments and result summary.

No additional commands are needed to run the simulated experiments.

## 6. Evaluation Metrics

We use the following metrics to evaluate our implementation.

| Metric | Purpose |
|---|---|
| Root Mean Squared Error (RMSE) | Measures differences between embeddings or deviation from the clean simulated data. |
| Cell Type Silhouette Score | Evaluates the separation of different cell types. |
| Batch Silhouette Score | Evaluates batch separation within each cell type using mean absolute silhouette values. |
| Same-source Neighbor Fraction | Measures the proportion of neighboring cells from the same source. |
| Inverse Simpson Score | Measures batch diversity among neighboring cells. |
| Pearson Correlation | Measures the similarity between corresponding corrected dimensions. |
| KNN Overlap | Evaluates the similarity of local neighborhoods between implementations. |
| Runtime | Compares computational efficiency. |

Cell type and batch silhouette scores are calculated for simulated datasets with known cell type labels.

## 7. Expected Outputs

All results are automatically saved in the `results/` folder.

| Output File | Description |
|---|---|
| `qc_by_source.csv` | Cell counts before and after quality control. |
| `source_mixing_metrics.csv` | Batch mixing metrics for the real dataset. |
| `embedding_comparison.png` | Comparison of embeddings before and after batch correction. |
| `diagnostics.png` | Numerical agreement and runtime comparison. |
| `all_simulation_metrics.csv` | Combined evaluation metrics for all five simulation experiments. |
| `run_summary.json` | Summary of parameters, runtime, convergence, and evaluation results. |

Each simulation experiment also generates a separate folder.

```text
results/
├── no_effect/
├── weak/
├── original/
├── strong/
└── unbalanced/
```

Each folder contains two files:

- `simulation.png`: Visualization of the clean, uncorrected, and corrected data.
- `simulation_metrics.csv`: Quantitative evaluation results for the corresponding experiment.

Running the program again will overwrite previous output files with the same names.

## 8. Documentation

For more information about the scientific background, mathematical methods, implementation, experimental results, and limitations, please refer to the [Project Documentation (PDF)](Documentation.pdf).

## 9. References

- [Harmony](https://github.com/immunogenomics/harmony)
- [harmonypy](https://github.com/slowkow/harmonypy)
- [HuBMAP Data Portal](https://portal.hubmapconsortium.org/)
