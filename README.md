# What Makes a Pull Request Complex? A Multidimensional Complexity Score for Modern Code Review

**Status: Submitted to EASE 2027**

31st International Conference on Evaluation and Assessment in Software Engineering (EASE), Hanoi, Vietnam.

[Manuscript](https://github.com/syd-kiwi/pr-complexity-paper/tree/main/paper) | [Notebooks](notebooks/) | [Scripts](scripts/)

This study presents a multidimensional framework for measuring pull request (PR) complexity. It considers changes to code and configuration, file breadth, work categories, and review activity. The study distinguishes complexity before and after review and evaluates its relationship with merge time.

## Reproduce the analysis

The notebooks are organized in the order of the analysis:

| Step | Notebook |
| --- | --- |
| 1 | [Build the dataset](notebooks/1.build_customer_dataset.ipynb) |
| 2 | [Clean the dataset](notebooks/2.clean_dataset.ipynb) |
| 3 | [Categorize PRs using keywords](notebooks/3.categorize_prs_keywords.ipynb) |
| 4 | [Calculate PR complexity scores](notebooks/4.calculate_pr_complexity_score.ipynb) |
| 5 | [Run component ablation analysis](notebooks/5.component_ablation_analysis.ipynb) |

For larger datasets, see the [scripts](scripts/).

## Getting started

From the repository root, install the main notebook dependencies and start Jupyter:

```bash
python -m pip install jupyterlab pandas numpy matplotlib seaborn scipy scikit-learn joblib tqdm langdetect wordcloud
python -m jupyterlab
```

Run the notebooks with `notebooks/` as their working directory so relative paths such as `../data/` resolve to the repository's data directory. Notebook 1 requires internal GitHub data access. If you already have the required PR data, start with notebook 2. Check input and output paths in each notebook before running it; update any machine-specific paths and ensure each step reads the preceding step's output.

## Data availability

The dataset is not currently available. We will release the dataset upon acceptance, subject to applicable data-sharing approvals.
