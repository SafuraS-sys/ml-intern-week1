# Week 1: Data Preprocessing & Cleaning (Titanic Dataset)

An end-to-end data preprocessing workflow in Python using Pandas, NumPy, and Scikit-learn on the Titanic dataset (`train.csv`). This pipeline cleans messy raw records, handles missing values, encodes categorical columns, scales numerical features, and exports a model-ready dataset (`cleaned_titanic.csv`).

## Workflow Overview
* **Initial Data Inspection:** Load `train.csv` (891 rows, 12 columns) using Pandas and inspect data types, summary statistics, and missing value counts.
* **Missing Value Handling:** Impute missing `Age` values (177 entries) using the dataset median (`28.0`), fill missing `Cabin` values (687 entries) with `'Unknown'`, and handle missing `Embarked` records cleanly.
* **Feature Selection:** Drop non-predictive or high-cardinality identifier columns such as `PassengerId` and `Name`.
* **Categorical Encoding:** Apply `LabelEncoder` to binary categories (`Sex`) and One-Hot Encoding (`pd.get_dummies`) to multi-class categorical features (`Embarked`).
* **Feature Scaling:** Normalize numerical columns with differing scales (`Age` and `Fare`) using Scikit-learn's `StandardScaler` so large-magnitude features do not dominate downstream model training.
* **Validation & Export:** Verify zero unintended nulls or formatting issues and save the processed dataset as `cleaned_titanic.csv`.

## Tools & Libraries
* Python, Pandas, NumPy
* Scikit-learn (`LabelEncoder`, `StandardScaler`)

## Output
* `cleaned_titanic.csv` — Cleaned, encoded, and scaled dataset ready for Week 2 supervised machine learning modeling.
