# Linear Regression with Gradient Descent, from scratch

Simple and multiple linear regression trained with batch gradient descent written in NumPy, without a machine learning library doing the fitting.

| Notebook | Data | Before training | After 500 steps |
|---|---|---|---|
| `1_simple_linear_regression_gd.ipynb` | 100 generated points, `y = 4 + 3x + noise` | MSE 49.81 | MSE 0.52 (`w = 2.82`, `b = 4.17`) |
| `2_multiple_linear_regression_gd.ipynb` | scikit-learn diabetes dataset, 10 features | Test MSE 26,549 | Test MSE 2,890, R² 0.455 |

"Before training" means all weights are zero.

## The update rule
```
error = y - (Xw + b)
w += lr * (2/n) * Xᵀ·error
b += lr * (2/n) * sum(error)
```
In the second notebook the features are standardised with the training set's mean and standard deviation only, so nothing leaks from the test set.

## Run it
```bash
pip install -r requirements.txt
jupyter notebook
```
