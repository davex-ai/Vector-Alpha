import seaborn as sns
import numpy as np
import matplotlib.pyplot as plt

from feature_engineering import features_to_scale, cols_to_minmax, X_train

# 1. Select the features you want to check (or use X_train.columns for all)
# Since you noticed similar weights, let's look at all of them
features_to_check = features_to_scale + cols_to_minmax

# 2. Calculate the correlation matrix
corr_matrix = X_train[features_to_check].corr()

# 3. Plot using a heatmap
plt.figure(figsize=(12, 10))
sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', fmt=".2f", linewidths=0.5)
plt.title("Feature Correlation Matrix")
plt.show()

# 4. To see just the top correlations without the heatmap:

corr_matrix.index.names = [None]
corr_matrix.columns.names = [None]

upper_tri = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))

# Now reset_index will use default names 'level_0' and 'level_1'
high_corr = upper_tri.stack().reset_index()
high_corr.columns = ['Feature 1', 'Feature 2', 'Correlation']

print("--- High Correlation Pairs (|corr| > 0.8) ---")
print(high_corr[high_corr['Correlation'].abs() > 0.8])