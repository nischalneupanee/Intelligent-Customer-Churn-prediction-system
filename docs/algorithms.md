# Classification Algorithms

This system compares three supervised binary classification algorithms on identical stratified train/test splits (`random_state=42`).

## 1. Logistic Regression (`sklearn.linear_model.LogisticRegression`)
- **How It Works:** Models the log-odds of customer churn as a linear combination of preprocessed features, then maps log-odds to a probability in `[0, 1]` using the sigmoid function:
  $$\sigma(z) = \frac{1}{1 + e^{-z}}$$
- **Decision Threshold:** Predictions default to `Churn = Yes` when $P(\text{Churn} = \text{Yes} \mid X) \ge 0.50$.
- **Configuration:** `max_iter=1000`, `class_weight="balanced"`, `random_state=42`, with `StandardScaler` on numerical features.
- **Strengths:** Fast training, well-calibrated probabilities, and directly interpretable coefficients showing direction and magnitude of each feature's association with churn.
- **Limitations:** Assumes a linear relationship in log-odds space and cannot capture complex non-linear feature interactions without manual feature engineering.

## 2. Decision Tree Classifier (`sklearn.tree.DecisionTreeClassifier`)
- **How It Works:** Recursively partitions the feature space using axis-aligned threshold splits (e.g., `Contract_Month-to-month == 1`, `tenure <= 12`) to maximize node purity (Gini impurity).
- **Regularization:** Constrained with `max_depth=6` and `min_samples_leaf=20` (`class_weight="balanced"`) to prevent memorizing training noise.
- **Strengths:** Captures non-linear interactions and produces human-readable decision rules.
- **Limitations:** High variance if unregularized; single trees can be sensitive to small perturbations in training data.

## 3. Random Forest Classifier (`sklearn.ensemble.RandomForestClassifier`)
- **How It Works:** An ensemble of 200 decision trees trained on bootstrap samples of the training set with random feature subsets considered at each split. Predictions average class probabilities across all trees.
- **Configuration:** `n_estimators=200`, `max_depth=10`, `min_samples_leaf=10`, `class_weight="balanced"`, `random_state=42`.
- **Strengths:** Reduces variance and overfitting compared to a single decision tree while modeling non-linear interactions robustly.
- **Limitations:** Less directly interpretable than Logistic Regression; larger memory footprint.
