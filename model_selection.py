# import joblib
# from sklearn.linear_model import LogisticRegression
# from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
# from sklearn.metrics import precision_score, recall_score
# from sklearn.model_selection import TimeSeriesSplit, GridSearchCV
# from sklearn.svm import SVC
# from feature_engineering import X, y, split_point, train_df, test_df, y_test, X_test, X_train, y_train
# import numpy as np
# import pandas as pd
# import matplotlib.pyplot as plt
#
# from feature_engineering import features_to_scale, df
#
# models = {
#     "LR": LogisticRegression(), # C (inverse regularization strength), penalty (l1 vs l2).
#     "RF": RandomForestClassifier(), # n_estimators, max_depth, min_samples_leaf.
#     "GBM": GradientBoostingClassifier(), # learning_rate , n_estimators, max_depth, and subsample.
#     "SVM": SVC()
# }
# tscv = TimeSeriesSplit(n_splits=5)
# print(list(X_test.columns))
#
# param_grids = {
#     "LR": {
#         'C': [0.1, 1.0, 10.0],
#         'penalty': ['l2'],
#         'solver': ['lbfgs']
#     },
#     "RF": {
#         'n_estimators': [100, 200],
#         'max_depth': [None, 10, 20],
#         'min_samples_leaf': [1, 5]
#     },
#     "GBM": {
#         'learning_rate': [0.01, 0.1],
#         'n_estimators': [100, 200],
#         'subsample': [0.8, 1.0]
#     },
#     "SVM": {
#         'C': [0.1, 1.0, 10.0],
#         'kernel': ['rbf', 'poly'],
#         'gamma': ['scale', 'auto']
#     }
# }
#
# best_models = {}
# if __name__ == "__main__":
#
#     for name, model in models.items():
#         print(f"--- Running Grid Search for {name} ---")
#
#         # We use 'precision' as the scoring because in trading,
#         # we care most about being right when we actually signal a "Buy" (y=1).
#         grid_search = GridSearchCV(
#             estimator=model,
#             param_grid=param_grids[name],
#             cv=tscv,
#             scoring='precision',
#             n_jobs=-1  # Use all CPU cores to speed it up
#         )
#
#         grid_search.fit(X_train, y_train)
#
#         best_models[name] = grid_search.best_estimator_
#         print(f"Best Params for {name}: {grid_search.best_params_}")
#         print(f"Best Score: {grid_search.best_score_:.4f}\n")
#
# def get_comprehensive_metrics(model, X_test, y_test, real_returns, cost_bps=10):
#     # 1. Get Predictions (0 or 1)
#     probs = model.predict_proba(X_test)[:, 1]
#     preds = (probs >= 0.50).astype(int)
#
#     cost_pct = cost_bps /10000
#
#     # 2. STATISTICAL METRICS (Use y_test)
#     precision = precision_score(y_test, preds, zero_division=0)
#     recall = recall_score(y_test, preds, zero_division=0)
#
#     # 3. FINANCIAL METRICS (Use real_returns)
#     strat_returns = (preds * real_returns) - (preds * cost_pct)
#     downside_std = strat_returns[strat_returns < 0].std()
#     sortino = (strat_returns.mean() / downside_std) * np.sqrt(252) if downside_std != 0 else 0
#
#     # Equity Curve
#     daily_portfolio_returns = strat_returns.groupby(level='Date').mean()
#     equity_curve = (1 + daily_portfolio_returns).cumprod()
#
#     # Profit Factor (Sum of Gains / Sum of Losses)
#     gains = strat_returns[strat_returns > 0].sum()
#     losses = abs(strat_returns[strat_returns < 0].sum())
#     profit_factor = gains / losses if losses != 0 else 0
#
#     # Max Drawdown
#     running_max = equity_curve.cummax()
#     drawdown = (equity_curve - running_max) / running_max
#     mdd = drawdown.min()
#
#     # Calmar Ratio (Annual Return / Max Drawdown)
#     annual_return = strat_returns.mean() * 252
#     calmar = annual_return / abs(mdd) if mdd != 0 else 0
#     total_trades = preds.sum()
#
#     # Sharpe Ratio
#     sharpe = (strat_returns.mean() / strat_returns.std()) * np.sqrt(252) if strat_returns.std() != 0 else 0
#
#     return {
#         "Precision": round(precision, 3),
#         "Recall": round(recall, 3),
#         "Sharpe": round(sharpe, 2),
#         "Sortino": round(sortino, 2),
#         "Profit Factor": round(profit_factor, 2),
#         "Calmar": round(calmar, 2),
#         "MDD": round(mdd, 4),
#         "EquityCurve": equity_curve
#     }
# financial_results = {}
# for name, tuned_model in best_models.items():
#     # Use X_test and y_test to ensure we aren't "cheating"
#     m = get_comprehensive_metrics(tuned_model, X_test, y_test, test_df['next_day_return'])
#
#     print(f"--- {name} FINAL EXAM ---")
#     print(f"Stats: Precision: {m['Precision']}, Recall: {m['Recall']}")
#     print(f"Money: Sharpe: {m['Sharpe']}, Profit Factor: {m['Profit Factor']}, Calmar: {m['Calmar']}")
#     print(f"Risk: Max Drawdown: {m['MDD']}\n")
#
#     # Plotting the Equity Curve
#     plt.plot(m['EquityCurve'], label=name)
#
# plt.legend()
# plt.title("Equity Curve Comparison")
# plt.show()
#
# # Check which features the LR model is actually using
# importance = pd.DataFrame({
#     'Feature': features_to_scale,
#     'Weight': best_models['LR'].coef_[0]
# }).sort_values(by='Weight', ascending=False)
# print(importance)
#
# joblib.dump(best_models['LR'], 'vector_alpha_lr_model.pkl')
