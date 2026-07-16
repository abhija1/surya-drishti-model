import pandas as pd
import numpy as np
import os
import joblib
from xgboost import XGBClassifier
from sklearn.metrics import classification_report, average_precision_score, confusion_matrix, roc_auc_score
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

FEATURE_COLS = ['sxr_flux','hxr_flux','hxr_error','sxr_deriv1','hxr_deriv1','sxr_deriv2','sxr_mean_60','sxr_std_60','sxr_max_60','hxr_mean_60','hxr_std_60','sxr_mean_300','sxr_std_300','sxr_max_300','hxr_mean_300','hxr_std_300','sxr_mean_1800','sxr_std_1800','sxr_max_1800','hxr_mean_1800','hxr_std_1800','hxr_sxr_ratio','sxr_lag_60','hxr_lag_60','sxr_lag_300','hxr_lag_300','sxr_lag_900','hxr_lag_900','sxr_lag_1800','hxr_lag_1800','sxr_log','hxr_log','hour','day_of_week']

print("Loading features...")
df = pd.read_parquet('data/features/features.parquet')
print(f"Shape: {df.shape}")
print(f"Flares: {df['label'].sum()}")

split_idx = int(len(df) * 0.8)
train = df.iloc[:split_idx]
test = df.iloc[split_idx:]

X_train = train[FEATURE_COLS].fillna(0)
y_train = train['label']
X_test = test[FEATURE_COLS].fillna(0)
y_test = test['label']

print(f"Train: {len(X_train)} | Flares: {y_train.sum()}")
print(f"Test:  {len(X_test)}  | Flares: {y_test.sum()}")

neg = (y_train == 0).sum()
pos = (y_train == 1).sum()
scale = neg / pos
print(f"scale_pos_weight: {scale:.1f}")

print("Training model...")
model = XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.05, scale_pos_weight=scale, subsample=0.8, colsample_bytree=0.8, eval_metric='aucpr', random_state=42, n_jobs=-1)
model.fit(X_train, y_train, eval_set=[(X_test, y_test)], verbose=50)

y_prob = model.predict_proba(X_test)[:, 1]
print("\n--- Threshold search ---")
best_f1 = 0
best_thresh = 0.3
for thresh in [0.1, 0.2, 0.3, 0.4, 0.5]:
    y_pred_t = (y_prob >= thresh).astype(int)
    if y_pred_t.sum() == 0:
        continue
    cm = confusion_matrix(y_test, y_pred_t)
    tn, fp, fn, tp = cm.ravel()
    prec = tp / (tp + fp + 1e-9)
    rec = tp / (tp + fn + 1e-9)
    f1 = 2 * prec * rec / (prec + rec + 1e-9)
    print(f"thresh={thresh} TP={tp} FP={fp} FN={fn} Prec={prec:.3f} Rec={rec:.3f} F1={f1:.3f}")
    if f1 > best_f1:
        best_f1 = f1
        best_thresh = thresh

print(f"\nBest threshold: {best_thresh}")
y_pred = (y_prob >= best_thresh).astype(int)
print(classification_report(y_test, y_pred, target_names=['No Flare','Flare'], zero_division=0))
print(f"PR-AUC:  {average_precision_score(y_test, y_prob):.4f}")
print(f"ROC-AUC: {roc_auc_score(y_test, y_prob):.4f}")
print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))

os.makedirs('reports', exist_ok=True)
feat_imp = pd.Series(model.feature_importances_, index=FEATURE_COLS).sort_values(ascending=False)
plt.figure(figsize=(10, 8))
feat_imp.head(20).plot(kind='barh', color='#00C2E0')
plt.xlabel('Importance')
plt.title('Top 20 Feature Importances')
plt.gca().invert_yaxis()
plt.tight_layout()
plt.savefig('reports/feature_importance.png', dpi=150)
print("Feature importance saved")

os.makedirs('models_registry', exist_ok=True)
joblib.dump({'model': model, 'threshold': best_thresh}, 'models_registry/xgb_nowcast_v1.pkl')
print("Model saved to models_registry/xgb_nowcast_v1.pkl")
