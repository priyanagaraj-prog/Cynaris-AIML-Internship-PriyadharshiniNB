# Notes on the supplied internship plan

The supplied 50-page plan is the source for the day titles, core tasks, Git expectations, evidence, viva prompts, and evaluation weighting.

## Plan inconsistencies preserved transparently
- W1D1 title/objective focus on NumPy arrays and statistics, while the supplied code sample mostly demonstrates Python variables, lists, dictionaries, and normalization.
- W1D2 title says Pandas manipulation, while the supplied code sample demonstrates functions, lambdas, list comprehensions, and filtering.
- W1D3 title says data loading/cleaning, while its sample code demonstrates NumPy arrays and matrix operations.
- W2D1 and W2D2 list the same encoding, scaling, and SelectKBest practical tasks. W2D2's supplied code instead demonstrates missing-value imputation.
- W2D3 title says SMOTE/imbalanced data, while the supplied sample demonstrates feature engineering on e-commerce orders.
- W3D2 title and code demonstrate logistic regression/classification, but its practical-task and viva text repeats W3D1 linear regression.
- W3D4 title says SVM/KNN, while its supplied sample compares a decision tree and random forest.
- W3D5 title says GridSearch/RandomSearch, while its supplied sample compares classifiers and varies K for KNN without using GridSearchCV or RandomizedSearchCV.

## Implementation policy in this repository
The stated day title and learning objective are used as the main target. The code sample's useful ideas are retained where appropriate, and missing title-aligned work is implemented. No mismatch is silently presented as if it were consistent.
