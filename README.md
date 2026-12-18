# PR Complexity Research

## Paper 1: What Makes a Pull Request Complex? A Multidimensional Complexity Score for Modern Code Review

**Status: Submitted to EASE 2027**

31st International Conference on Evaluation and Assessment in Software Engineering (EASE), Hanoi, Vietnam.

[Manuscript](https://github.com/syd-kiwi/pr-complexity-paper/tree/main/paper) | [Code and notebooks](paper1/)

This study presents a multidimensional framework for measuring pull request (PR) complexity. It considers changes to code and configuration, file breadth, work categories, and review activity. The study distinguishes complexity before and after review and evaluates its relationship with merge time.

### Reproduce the analysis

The notebooks are organized in the order of the analysis:

| Step | Notebook |
| --- | --- |
| 1 | [Build the dataset](paper1/notebooks/1.build_customer_dataset.ipynb) |
| 2 | [Clean the dataset](paper1/notebooks/2.clean_dataset.ipynb) |
| 3 | [Categorize PRs using keywords](paper1/notebooks/3.categorize_prs_keywords.ipynb) |
| 4 | [Calculate PR complexity scores](paper1/notebooks/4.calculate_pr_complexity_score.ipynb) |
| 5 | [Run component ablation analysis](paper1/notebooks/5.component_ablation_analysis.ipynb) |

For larger datasets, see the [scripts](paper1/scripts/). Exploratory notebooks are located in [additional analysis](paper1/additional_analysis/).

### Getting started

From the repository root, install the main notebook dependencies and start Jupyter:

```bash
python -m pip install jupyterlab pandas numpy matplotlib seaborn scipy scikit-learn joblib tqdm langdetect wordcloud
python -m jupyterlab
```

The original dataset is not included. Notebook 1 requires internal GitHub data access. If you already have the required PR data, start with notebook 2. Check the input and output paths in each notebook before running it.

## Paper 2: Copilot Access and PR Merge Time

Separate research on differences in PR characteristics by Copilot access and machine learning models for merge time prediction.

See the [Paper 2 documentation](paper2/README.md) for its code and instructions. Copilot access does not confirm actual tool use.

[Paper 2 manuscript](https://github.com/syd-kiwi/An-Empirical-Study-of-the-Pull-Based-Software-Development-Model/tree/main/paper)
