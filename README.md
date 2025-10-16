# Missing Data Imputation Strategies for Credit Card Default Prediction

## Project Overview
This repository contains a comprehensive analysis of different imputation strategies for handling missing data in the UCI Credit Card Default dataset. The project is part of the DA5401 course assignment (A6), focusing on regression-based techniques for missing value imputation.

## Author
- **Name:** Saranath P
- **Roll:** DA25E003

## Objective
This project addresses the common challenge of missing data in real-world datasets. It explores and compares six different strategies for handling missing values and evaluates their effectiveness based on the performance of a downstream Logistic Regression model trained to predict credit card default.

## Dataset
The [UCI Credit Card Default dataset](https://archive.ics.uci.edu/ml/datasets/default+of+credit+card+clients) is used for this analysis. The original dataset is complete, but missing values are artificially introduced in key features (`AGE` and `BILL_AMT1`) to simulate real-world scenarios with incomplete data.

## Methodology

### Data Preparation
- Load the original dataset and artificially introduce Missing At Random (MAR) values into the selected features
- 8% of values in `AGE` and `BILL_AMT1` are randomly set to missing

### Imputation Strategies
1. **Strategy 0 (Gold Standard):** Use the original, complete dataset
2. **Strategy 1 (Baseline):** Simple Median Imputation
3. **Strategy 2:** Linear Regression Imputation
4. **Strategy 3a:** Non-Linear Regression Imputation using K-Nearest Neighbors
5. **Strategy 3b:** Non-Linear Regression Imputation using Decision Tree
6. **Strategy 4 (Advanced):** Iterative Imputation (MICE)
7. **Strategy 5 (Control):** Listwise Deletion

### Model Training & Evaluation
- For each resulting dataset, a Logistic Regression classifier is trained to predict credit card default
- Performance metrics include accuracy, precision, recall, and F1-score
- Confusion matrices are used to visualize model performance

## Key Findings

1. **Imputation Quality vs. Model Performance**
   - The Decision Tree Regressor had the lowest Mean Squared Error (MSE = 60.63), making it the most accurate imputer
   - This superior imputation quality translated to better downstream classification performance

2. **Performance Rankings**
   - The Decision Tree imputation strategy achieved a recall of 0.71, nearly matching the gold standard (0.72)
   - Simple median imputation performed surprisingly well despite its simplicity
   - Iterative imputation and listwise deletion showed lower performance

3. **The Decision Tree Advantage**
   - Provides contextual imputation by capturing non-linear interactions
   - Acts as implicit feature engineering for the linear classification model
   - Creates highly plausible imputed values based on other features

## Conclusion

The experiment demonstrates that while simple imputation methods can provide a reasonable baseline, a well-chosen model-based imputation strategy (particularly Decision Tree Regression) can yield significant performance gains. This validates that investing in accurate and context-aware methods for handling missing data is crucial for maximizing the predictive power of machine learning pipelines.

## How to Run

1. Clone this repository
2. Ensure you have all required dependencies installed (see below)
3. Open and run `da25e003.ipynb` in Jupyter Notebook or JupyterLab

## Dependencies

- Python 3.x
- pandas
- numpy
- matplotlib
- seaborn
- scikit-learn

## License

This project is part of an academic assignment for the DA5401 course.