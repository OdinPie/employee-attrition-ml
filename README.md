## Employee Attrition ML

Supervised machine learning pipeline to predict employee attrition using the classic HR attrition dataset. The project includes configurable training, hyperparameter tuning, and rich evaluation (error analysis, fairness checks, and feature importance).

### Features

- **Config‑driven pipeline**: All key settings are controlled via `configs/config.yaml`.
- **Multiple models**: Logistic Regression, Random Forest, SVM, and XGBoost.
- **Hyperparameter tuning**: Randomized search with cross‑validation across all models.
- **Evaluation suite**: Test metrics, overfitting check (CV vs test), error analysis, fairness analysis, and feature ablation.
- **Reproducibility**: Seeded splits and model training; experiment logs written to `experiments/`.

### Project Structure

- `src/`
  - `train.py`: Trains the final model pipeline and runs evaluation.
  - `tune.py`: Tunes all supported models and saves the best hyperparameters.
  - `models.py`: Model factory and loader for tuned models.
  - `evaluate.py`: Comprehensive evaluation (metrics, bias/fairness, ablation, reporting).
  - `data_loader.py`, `preprocessing.py`, `utils.py`, etc.: Data loading, preprocessing, and utilities.
- `configs/config.yaml`: Main configuration for data, model, and logging.
- `data/raw/`: Expected location of the raw HR attrition CSV file.
- `experiments/`: Logs, best hyperparameters, and analysis reports.
- `models/`: Serialized trained pipelines (e.g., `final_pipeline.pkl`).

### Requirements

- **Python**: 3.9+ (recommended)
- **Dependencies**: Listed in `requirements.txt`

Install dependencies (preferably inside a virtual environment or conda env):

```bash
pip install -r requirements.txt
```

Example with **conda**:

```bash
conda create -n attrition-ml python=3.9
conda activate attrition-ml
pip install -r requirements.txt
```

### Data

By default, the config expects the dataset at:

- `data/raw/10-HR-Employee-Attrition.csv`

You can download the IBM HR analytics attrition dataset from Kaggle:

- [IBM HR Analytics Employee Attrition & Performance](https://www.kaggle.com/datasets/pavansubhasht/ibm-hr-analytics-attrition-dataset)

If your file lives elsewhere or has a different name, update `data.path` in `configs/config.yaml`.

#### Dataset characteristics

- **Class distribution**: The target variable (`Attrition`) is imbalanced, with **No ≈ 83.88%** and **Yes ≈ 16.12%** of samples (see chart below). This imbalance is explicitly handled via the `imbalance.method` setting in `configs/config.yaml`.

<img src="images/bias.png" alt="Attrition class distribution (No vs Yes)" width="450">

- **Outliers**: A boxplot (below) highlights several apparent outliers. On closer inspection these points reflect meaningful variation in the HR dataset rather than data errors, so **no automatic outlier removal was applied** and all observations were retained for modeling.

<img src="images/outliers.png" alt="Boxplot of key numeric variables with apparent outliers" width="450">

### Usage

All commands assume the repository root as the working directory.

- **1. Hyperparameter tuning** (optional but recommended):

```bash
python src/tune.py --config configs/config.yaml --n-iter 20
```

This evaluates Logistic Regression, Random Forest, SVM, and XGBoost, then saves the best configuration to `experiments/best_hyperparameters.json`.

- **2. Train final model and run evaluation**:

```bash
python src/train.py --config configs/config.yaml
```

This will:

- Load the raw data and split into train/test sets.
- Build the preprocessing + model `Pipeline`.
- Train the tuned model.
- Print test metrics and overfitting diagnostics.
- Optionally save the trained pipeline to `models/final_pipeline.pkl` and logs/reports in `experiments/` (controlled via `logging` in the config).

### Configuration

Key fields in `configs/config.yaml`:

- **`seed`**: Global random seed for reproducibility.
- **`data.path`**: Path to the raw CSV dataset.
- **`data.test_size`**: Test split proportion (e.g., `0.2`).
- **`model.type`**: Initial model type (logistic, random_forest, svm, xgboost).
- **`imbalance.method`**: Strategy for class imbalance (`class_weight`, `smote`, or `none`).
- **`logging.save_model`**: Whether to save the trained pipeline.
- **`logging.save_logs`**: Whether to write experiment logs and analysis reports.

### Outputs

Depending on configuration, running tuning + training will produce:

- `experiments/best_hyperparameters.json`: Best model type and hyperparameters.
- `experiments/logs.csv`: Summary of test metrics across runs.
- `experiments/evaluation_summary.txt`: Detailed evaluation summary.
- `experiments/fairness_analysis.txt`: Bias and fairness metrics.
- `experiments/feature_significance.txt`: Statistical feature significance analysis.
- `experiments/feature_ablation.txt`: Feature ablation impacts (if enabled).
- `models/final_pipeline.pkl`: Serialized sklearn `Pipeline` (preprocessing + final model).

### Notes

- Ensure the `data/`, `experiments/`, and `models/` folders exist before running scripts (create them if needed).
- For experimentation, you can duplicate and modify `configs/config.yaml` (e.g., `configs/config_experiment.yaml`) and point the `--config` flag at the new file.

### License & Usage

- **Intended use**: This project is provided for **educational and research purposes**.
- **Code**: You may use, modify, and extend the code freely. No warranty is provided.
- **Dataset**: The HR attrition dataset is owned by its original provider and distributed via Kaggle. Ensure you comply with the dataset’s original license and Kaggle’s terms of use, especially for any non-educational or commercial use.