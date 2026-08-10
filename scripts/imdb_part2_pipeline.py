"""
IMDB Top 1000 — Part 2: Full Model Comparison Pipeline
=======================================================
Regression  : Linear (M1-M3), Ridge, Lasso, kNN, Decision Tree, Random Forest
Classification : Logistic Regression, kNN, Decision Tree, Random Forest
Cross-Validation : 5-fold CV for best reg + best clf model
Final leaderboard chart for all models
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from sklearn.linear_model import LinearRegression, Ridge, Lasso, LogisticRegression
from sklearn.neighbors import KNeighborsRegressor, KNeighborsClassifier
from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.metrics import (mean_squared_error, mean_absolute_error,
                             accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix, roc_curve, auc)
from sklearn.model_selection import cross_val_score
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

OUT  = r"C:\Users\chethan\.gemini\antigravity-ide\scratch\imdb_analysis"
DATA = r"C:\Users\chethan\Downloads\top_1000.txt"

# ─────────────────────────────────────────────
# COLOUR PALETTE
# ─────────────────────────────────────────────
BLUE   = '#2196F3'
GREEN  = '#4CAF50'
ORANGE = '#FF9800'
RED    = '#F44336'
PURPLE = '#9C27B0'
TEAL   = '#009688'
PINK   = '#E91E63'
AMBER  = '#FFC107'
COLORS = [BLUE, GREEN, ORANGE, RED, PURPLE, TEAL, PINK, AMBER]

plt.rcParams.update({
    'font.family': 'DejaVu Sans',
    'axes.spines.top': False,
    'axes.spines.right': False,
    'axes.grid': True,
    'grid.alpha': 0.3,
})

# ═══════════════════════════════════════════════════════════════
# 0.  DATA LOADING & CLEANING  (same pipeline as Part 1)
# ═══════════════════════════════════════════════════════════════
print("=" * 60)
print("  LOADING & CLEANING DATA")
print("=" * 60)

raw = pd.read_csv(DATA)

df = raw.rename(columns={
    'Series_Title' : 'movie_title',
    'Released_Year': 'title_year',
    'IMDB_Rating'  : 'IMDB_score',
    'Genre'        : 'genres',
    'Runtime'      : 'duration_raw',
    'Certificate'  : 'content_rating',
    'Gross'        : 'gross_raw',
    'Meta_score'   : 'meta_score',
    'No_of_Votes'  : 'no_of_votes',
}).copy()

df['duration']   = df['duration_raw'].str.extract(r'(\d+)').astype(float)
df['gross']      = pd.to_numeric(df['gross_raw'].str.replace(',', '', regex=False), errors='coerce') / 1e6
df['title_year'] = pd.to_numeric(df['title_year'], errors='coerce')
df['budget']     = pd.to_numeric(df['meta_score'], errors='coerce')
df = df[df['IMDB_score'].notna()].copy()

for col in ['gross', 'budget', 'duration']:
    df[col] = df[col].fillna(df[col].mean())
df['title_year'] = df['title_year'].fillna(df['title_year'].median())

df['genre'] = df['genres'].str.split(',').str[0].str.strip()
gc = df['genre'].value_counts()
df['genre'] = df['genre'].apply(lambda g: g if gc.get(g, 0) > 10 else 'Other')

RARE = {'Not Rated','Unrated','Passed','Approved','TV-PG','TV-14','TV-MA','GP','X'}
rc = df['content_rating'].value_counts()
df['rating'] = df['content_rating'].apply(
    lambda r: 'Other' if (pd.isna(r) or r in RARE or rc.get(r, 0) <= 10) else r)

# ─── binary classification target ───
THRESHOLD = 8.0
df['high_score'] = (df['IMDB_score'] >= THRESHOLD).astype(int)
print(f"  high_score distribution (>={THRESHOLD}):")
print(f"    0 (low)  : {(df['high_score']==0).sum()}")
print(f"    1 (high) : {(df['high_score']==1).sum()}")

data = df[['movie_title','gross','budget','title_year','duration',
           'genre','rating','IMDB_score','high_score','no_of_votes']].copy()

# ═══════════════════════════════════════════════════════════════
# 1.  FEATURE ENGINEERING
# ═══════════════════════════════════════════════════════════════
NUM_FEATS = ['gross', 'title_year', 'budget', 'duration']

genre_dummies  = pd.get_dummies(data['genre'],  prefix='genre',  drop_first=True)
rating_dummies = pd.get_dummies(data['rating'], prefix='rating', drop_first=True)

X_full = pd.concat([data[NUM_FEATS], genre_dummies, rating_dummies], axis=1).astype(float)
y_reg  = data['IMDB_score'].values
y_clf  = data['high_score'].values

# Train / Validation split (same seed as Part 1)
np.random.seed(42)
idx   = np.random.permutation(len(data))
split = int(0.7 * len(data))
tr_i, va_i = idx[:split], idx[split:]

X_tr, X_va = X_full.iloc[tr_i], X_full.iloc[va_i]
y_reg_tr, y_reg_va = y_reg[tr_i], y_reg[va_i]
y_clf_tr, y_clf_va = y_clf[tr_i], y_clf[va_i]

# Scaled versions (for kNN, Logistic, Ridge, Lasso)
scaler   = StandardScaler()
Xs_tr    = scaler.fit_transform(X_tr)
Xs_va    = scaler.transform(X_va)

print(f"\n  Train: {len(tr_i)} rows | Validation: {len(va_i)} rows")
print(f"  Features: {X_full.shape[1]}")

# ═══════════════════════════════════════════════════════════════
# 2.  REGRESSION TRACK
# ═══════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("  REGRESSION TRACK  (target: IMDB_score)")
print("=" * 60)

def reg_metrics(name, model, X_v, y_v, scaled=False):
    Xv = X_v
    pred = model.predict(Xv)
    rmse = np.sqrt(mean_squared_error(y_v, pred))
    mae  = mean_absolute_error(y_v, pred)
    print(f"  {name:<40s}  RMSE={rmse:.4f}  MAE={mae:.4f}")
    return {'Model': name, 'RMSE': round(rmse,4), 'MAE': round(mae,4), '_pred': pred}

reg_results = []

# ── Linear models (from Part 1, re-trained on new features) ──
lm1 = LinearRegression().fit(X_tr[NUM_FEATS], y_reg_tr)
reg_results.append(reg_metrics("Linear (numeric only)", lm1, X_va[NUM_FEATS], y_reg_va))

lm_full = LinearRegression().fit(X_tr, y_reg_tr)
reg_results.append(reg_metrics("Linear (all features)", lm_full, X_va, y_reg_va))

# ── Ridge ──
best_ridge, best_rmse = None, 9e9
for alpha in [0.01, 0.1, 1.0, 10.0, 100.0]:
    m = Ridge(alpha=alpha).fit(Xs_tr, y_reg_tr)
    r = np.sqrt(mean_squared_error(y_reg_va, m.predict(Xs_va)))
    if r < best_rmse:
        best_rmse, best_ridge = r, m
reg_results.append(reg_metrics("Ridge Regression (best alpha)", best_ridge, Xs_va, y_reg_va))

# ── Lasso ──
best_lasso, best_rmse = None, 9e9
for alpha in [0.0001, 0.001, 0.01, 0.1]:
    m = Lasso(alpha=alpha, max_iter=5000).fit(Xs_tr, y_reg_tr)
    r = np.sqrt(mean_squared_error(y_reg_va, m.predict(Xs_va)))
    if r < best_rmse:
        best_rmse, best_lasso = r, m
reg_results.append(reg_metrics("Lasso Regression (best alpha)", best_lasso, Xs_va, y_reg_va))

# ── kNN Regressor ──
best_knn_r, best_rmse = None, 9e9
for k in [3, 5, 7, 11, 15, 21]:
    m = KNeighborsRegressor(n_neighbors=k).fit(Xs_tr, y_reg_tr)
    r = np.sqrt(mean_squared_error(y_reg_va, m.predict(Xs_va)))
    if r < best_rmse:
        best_rmse, best_knn_r = r, m
reg_results.append(reg_metrics(f"kNN Regressor (best k={best_knn_r.n_neighbors})", best_knn_r, Xs_va, y_reg_va))

# ── Decision Tree Regressor ──
best_dt_r, best_rmse = None, 9e9
for d in [3, 4, 5, 7, None]:
    m = DecisionTreeRegressor(max_depth=d, random_state=42).fit(X_tr, y_reg_tr)
    r = np.sqrt(mean_squared_error(y_reg_va, m.predict(X_va)))
    if r < best_rmse:
        best_rmse, best_dt_r = r, m
reg_results.append(reg_metrics(f"Decision Tree Regressor (depth={best_dt_r.max_depth})", best_dt_r, X_va, y_reg_va))

# ── Random Forest Regressor ──
best_rf_r, best_rmse = None, 9e9
for d in [5, 10, None]:
    m = RandomForestRegressor(n_estimators=150, max_depth=d, random_state=42, n_jobs=-1).fit(X_tr, y_reg_tr)
    r = np.sqrt(mean_squared_error(y_reg_va, m.predict(X_va)))
    if r < best_rmse:
        best_rmse, best_rf_r = r, m
reg_results.append(reg_metrics(f"Random Forest Regressor (depth={best_rf_r.max_depth})", best_rf_r, X_va, y_reg_va))

reg_df = pd.DataFrame([{k: v for k, v in r.items() if k != '_pred'} for r in reg_results])
reg_df = reg_df.sort_values('RMSE').reset_index(drop=True)
print(f"\n  REGRESSION LEADERBOARD:\n{reg_df.to_string(index=False)}")
print(f"\n  [BEST] Best regression model: {reg_df.iloc[0]['Model']}")

# ═══════════════════════════════════════════════════════════════
# 3.  CLASSIFICATION TRACK
# ═══════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print(f"  CLASSIFICATION TRACK  (target: high_score >= {THRESHOLD})")
print("=" * 60)

def clf_metrics(name, model, X_v, y_v):
    pred  = model.predict(X_v)
    prob  = model.predict_proba(X_v)[:, 1] if hasattr(model, 'predict_proba') else None
    acc   = accuracy_score(y_v, pred)
    prec  = precision_score(y_v, pred, zero_division=0)
    rec   = recall_score(y_v, pred, zero_division=0)
    f1    = f1_score(y_v, pred, zero_division=0)
    print(f"  {name:<45s}  Acc={acc:.3f}  P={prec:.3f}  R={rec:.3f}  F1={f1:.3f}")
    return {'Model': name, 'Accuracy': round(acc,4), 'Precision': round(prec,4),
            'Recall': round(rec,4), 'F1': round(f1,4), '_prob': prob, '_pred': pred}

clf_results = []

# ── Logistic Regression ──
best_lr, best_f1 = None, -1
for C in [0.01, 0.1, 1.0, 10.0, 100.0]:
    m = LogisticRegression(C=C, max_iter=1000, random_state=42).fit(Xs_tr, y_clf_tr)
    f = f1_score(y_clf_va, m.predict(Xs_va), zero_division=0)
    if f > best_f1:
        best_f1, best_lr = f, m
clf_results.append(clf_metrics("Logistic Regression (best C)", best_lr, Xs_va, y_clf_va))

# ── kNN Classifier ──
best_knn_c, best_f1 = None, -1
for k in [3, 5, 7, 11, 15, 21]:
    m = KNeighborsClassifier(n_neighbors=k).fit(Xs_tr, y_clf_tr)
    f = f1_score(y_clf_va, m.predict(Xs_va), zero_division=0)
    if f > best_f1:
        best_f1, best_knn_c = f, m
clf_results.append(clf_metrics(f"kNN Classifier (best k={best_knn_c.n_neighbors})", best_knn_c, Xs_va, y_clf_va))

# ── Decision Tree Classifier ──
best_dt_c, best_f1 = None, -1
for d in [3, 4, 5, 7, None]:
    m = DecisionTreeClassifier(max_depth=d, random_state=42).fit(X_tr, y_clf_tr)
    f = f1_score(y_clf_va, m.predict(X_va), zero_division=0)
    if f > best_f1:
        best_f1, best_dt_c = f, m
clf_results.append(clf_metrics(f"Decision Tree Classifier (depth={best_dt_c.max_depth})", best_dt_c, X_va, y_clf_va))

# ── Random Forest Classifier ──
best_rf_c, best_f1 = None, -1
for d in [5, 10, None]:
    m = RandomForestClassifier(n_estimators=150, max_depth=d, random_state=42, n_jobs=-1).fit(X_tr, y_clf_tr)
    f = f1_score(y_clf_va, m.predict(X_va), zero_division=0)
    if f > best_f1:
        best_f1, best_rf_c = f, m
clf_results.append(clf_metrics(f"Random Forest Classifier (depth={best_rf_c.max_depth})", best_rf_c, X_va, y_clf_va))

clf_df = pd.DataFrame([{k: v for k, v in r.items() if k not in ('_prob','_pred')} for r in clf_results])
clf_df = clf_df.sort_values('F1', ascending=False).reset_index(drop=True)
print(f"\n  CLASSIFICATION LEADERBOARD:\n{clf_df.to_string(index=False)}")
print(f"\n  [BEST] Best classifier: {clf_df.iloc[0]['Model']}")

# ═══════════════════════════════════════════════════════════════
# 4.  CROSS-VALIDATION (5-fold)
# ═══════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("  5-FOLD CROSS-VALIDATION")
print("=" * 60)

# Best regression model on full (scaled) data
cv_reg = cross_val_score(
    RandomForestRegressor(n_estimators=150, max_depth=best_rf_r.max_depth, random_state=42),
    X_full, y_reg, cv=5, scoring='neg_root_mean_squared_error', n_jobs=-1)
cv_reg_rmse = -cv_reg
print(f"  Random Forest Regressor  — CV RMSE: {cv_reg_rmse.mean():.4f} ± {cv_reg_rmse.std():.4f}")

cv_clf = cross_val_score(
    RandomForestClassifier(n_estimators=150, max_depth=best_rf_c.max_depth, random_state=42),
    X_full, y_clf, cv=5, scoring='f1', n_jobs=-1)
print(f"  Random Forest Classifier — CV F1  : {cv_clf.mean():.4f} ± {cv_clf.std():.4f}")

# ═══════════════════════════════════════════════════════════════
# 5.  PLOTS
# ═══════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("  GENERATING PLOTS")
print("=" * 60)

# ── Plot 1: Regression Leaderboard ──────────────────────────
fig, ax = plt.subplots(figsize=(11, 5))
colors_r = [GREEN if i == 0 else BLUE for i in range(len(reg_df))]
bars = ax.barh(reg_df['Model'][::-1], reg_df['RMSE'][::-1], color=colors_r[::-1], edgecolor='none', height=0.55)
for bar, val in zip(bars, reg_df['RMSE'][::-1]):
    ax.text(bar.get_width() + 0.001, bar.get_y() + bar.get_height()/2,
            f'{val:.4f}', va='center', fontsize=9, fontweight='bold')
ax.set_xlabel('Validation RMSE (lower is better)', fontsize=11)
ax.set_title('Regression Model Comparison — RMSE', fontsize=14, fontweight='bold')
ax.set_xlim(0, reg_df['RMSE'].max() * 1.18)
fig.tight_layout()
fig.savefig(f"{OUT}/regression_leaderboard.png", dpi=150)
plt.close(fig)
print("  Saved: regression_leaderboard.png")

# ── Plot 2: Classification Leaderboard ──────────────────────
metrics_clf = ['Accuracy', 'Precision', 'Recall', 'F1']
x = np.arange(len(clf_df))
w = 0.2
fig, ax = plt.subplots(figsize=(11, 5))
for i, (metric, col) in enumerate(zip(metrics_clf, COLORS)):
    bars = ax.bar(x + i*w, clf_df[metric], width=w, label=metric, color=col, edgecolor='none')
ax.set_xticks(x + w*1.5)
ax.set_xticklabels(clf_df['Model'], rotation=12, ha='right', fontsize=9)
ax.set_ylim(0, 1.15)
ax.set_ylabel('Score', fontsize=11)
ax.set_title('Classification Model Comparison', fontsize=14, fontweight='bold')
ax.legend(loc='upper right', fontsize=9)
fig.tight_layout()
fig.savefig(f"{OUT}/classification_leaderboard.png", dpi=150)
plt.close(fig)
print("  Saved: classification_leaderboard.png")

# ── Plot 3: Feature Importance (RF Regressor) ───────────────
feat_imp = pd.Series(best_rf_r.feature_importances_, index=X_full.columns)
feat_imp = feat_imp.sort_values(ascending=True).tail(15)
fig, ax = plt.subplots(figsize=(9, 6))
bars = ax.barh(feat_imp.index, feat_imp.values,
               color=[BLUE if v > feat_imp.quantile(0.75) else '#90CAF9' for v in feat_imp.values],
               edgecolor='none')
ax.set_xlabel('Feature Importance (Mean Decrease Impurity)', fontsize=11)
ax.set_title('Random Forest — Top 15 Feature Importances\n(Regression: IMDB Score)', fontsize=13, fontweight='bold')
fig.tight_layout()
fig.savefig(f"{OUT}/feature_importance.png", dpi=150)
plt.close(fig)
print("  Saved: feature_importance.png")

# ── Plot 4: Confusion Matrix (Best Classifier) ──────────────
best_clf_name = clf_df.iloc[0]['Model']
best_clf_obj  = [r for r in clf_results if r['Model'] == best_clf_name][0]
best_pred     = best_clf_obj['_pred']
cm = confusion_matrix(y_clf_va, best_pred)
fig, ax = plt.subplots(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
            xticklabels=['Low (<8.0)', 'High (≥8.0)'],
            yticklabels=['Low (<8.0)', 'High (≥8.0)'],
            linewidths=0.5, linecolor='white',
            annot_kws={'size': 14, 'weight': 'bold'})
ax.set_xlabel('Predicted', fontsize=12)
ax.set_ylabel('Actual', fontsize=12)
ax.set_title(f'Confusion Matrix\n{best_clf_name}', fontsize=12, fontweight='bold')
fig.tight_layout()
fig.savefig(f"{OUT}/confusion_matrix.png", dpi=150)
plt.close(fig)
print("  Saved: confusion_matrix.png")

# ── Plot 5: ROC Curves ──────────────────────────────────────
fig, ax = plt.subplots(figsize=(8, 6))
for res, color in zip(clf_results, COLORS):
    if res['_prob'] is not None:
        fpr, tpr, _ = roc_curve(y_clf_va, res['_prob'])
        roc_auc = auc(fpr, tpr)
        lbl = res['Model'].split('(')[0].strip()
        ax.plot(fpr, tpr, color=color, lw=2, label=f'{lbl} (AUC={roc_auc:.3f})')
ax.plot([0,1],[0,1], 'k--', lw=1, alpha=0.5, label='Random Classifier')
ax.set_xlabel('False Positive Rate', fontsize=12)
ax.set_ylabel('True Positive Rate', fontsize=12)
ax.set_title('ROC Curves — All Classifiers', fontsize=14, fontweight='bold')
ax.legend(loc='lower right', fontsize=9)
fig.tight_layout()
fig.savefig(f"{OUT}/roc_curves.png", dpi=150)
plt.close(fig)
print("  Saved: roc_curves.png")

# ── Plot 6: CV Results (5-fold) ─────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
axes[0].bar(range(1, 6), cv_reg_rmse, color=BLUE, edgecolor='none', width=0.5)
axes[0].axhline(cv_reg_rmse.mean(), color=RED, lw=2, ls='--',
                label=f'Mean={cv_reg_rmse.mean():.4f}')
axes[0].set_title('RF Regressor — 5-Fold CV RMSE', fontsize=12, fontweight='bold')
axes[0].set_xlabel('Fold'); axes[0].set_ylabel('RMSE')
axes[0].legend(); axes[0].set_xticks(range(1,6))

axes[1].bar(range(1, 6), cv_clf, color=GREEN, edgecolor='none', width=0.5)
axes[1].axhline(cv_clf.mean(), color=RED, lw=2, ls='--',
                label=f'Mean={cv_clf.mean():.4f}')
axes[1].set_title('RF Classifier — 5-Fold CV F1', fontsize=12, fontweight='bold')
axes[1].set_xlabel('Fold'); axes[1].set_ylabel('F1 Score')
axes[1].legend(); axes[1].set_xticks(range(1,6))
fig.tight_layout()
fig.savefig(f"{OUT}/cross_validation.png", dpi=150)
plt.close(fig)
print("  Saved: cross_validation.png")

# ── Plot 7: Master Leaderboard ───────────────────────────────
fig = plt.figure(figsize=(14, 9))
fig.patch.set_facecolor('#1A1A2E')
gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.45, wspace=0.4)

# Regression RMSE subplot
ax1 = fig.add_subplot(gs[0, :])
ax1.set_facecolor('#16213E')
colors_r2 = [GREEN if i == 0 else '#4A90D9' for i in range(len(reg_df))]
b1 = ax1.barh(reg_df['Model'][::-1], reg_df['RMSE'][::-1],
              color=colors_r2[::-1], edgecolor='none', height=0.55)
for bar, val in zip(b1, reg_df['RMSE'][::-1]):
    ax1.text(bar.get_width() + 0.0005, bar.get_y() + bar.get_height()/2,
             f'{val:.4f}', va='center', fontsize=8.5, fontweight='bold', color='white')
ax1.set_xlabel('RMSE', fontsize=10, color='#AAAAAA')
ax1.set_title('[REG] Regression Models', fontsize=12, fontweight='bold', color='white', pad=8)
ax1.tick_params(colors='#CCCCCC', labelsize=8)
ax1.set_xlim(0, reg_df['RMSE'].max() * 1.2)
ax1.spines[:].set_color('#333355')
ax1.set_facecolor('#16213E')

# Classification F1 subplot
ax2 = fig.add_subplot(gs[1, 0])
ax2.set_facecolor('#16213E')
colors_c2 = [GREEN if i == 0 else '#4A90D9' for i in range(len(clf_df))]
b2 = ax2.barh(clf_df['Model'][::-1], clf_df['F1'][::-1],
              color=colors_c2[::-1], edgecolor='none', height=0.55)
for bar, val in zip(b2, clf_df['F1'][::-1]):
    ax2.text(bar.get_width() + 0.003, bar.get_y() + bar.get_height()/2,
             f'{val:.4f}', va='center', fontsize=8.5, fontweight='bold', color='white')
ax2.set_xlabel('F1 Score', fontsize=10, color='#AAAAAA')
ax2.set_title('[CLF] Classifiers', fontsize=12, fontweight='bold', color='white', pad=8)
ax2.tick_params(colors='#CCCCCC', labelsize=8)
ax2.set_xlim(0, 1.15)
ax2.spines[:].set_color('#333355')

# CV results subplot
ax3 = fig.add_subplot(gs[1, 1])
ax3.set_facecolor('#16213E')
cv_labels = ['RF Reg\n(RMSE)', 'RF Clf\n(F1)']
cv_means  = [cv_reg_rmse.mean(), cv_clf.mean()]
cv_stds   = [cv_reg_rmse.std(),  cv_clf.std()]
bars3 = ax3.bar(cv_labels, cv_means, color=[BLUE, GREEN], edgecolor='none', width=0.4,
                yerr=cv_stds, capsize=6, error_kw={'color':'white','lw':2})
for bar, val in zip(bars3, cv_means):
    ax3.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
             f'{val:.4f}', ha='center', fontsize=10, fontweight='bold', color='white')
ax3.set_title('[CV] 5-Fold CV Results', fontsize=12, fontweight='bold', color='white', pad=8)
ax3.tick_params(colors='#CCCCCC', labelsize=9)
ax3.spines[:].set_color('#333355')

fig.suptitle('IMDB Top 1000 — Full Model Comparison Pipeline',
             fontsize=16, fontweight='bold', color='white', y=0.98)
fig.savefig(f"{OUT}/master_leaderboard.png", dpi=150, facecolor=fig.get_facecolor())
plt.close(fig)
print("  Saved: master_leaderboard.png")

# ═══════════════════════════════════════════════════════════════
# 6.  FINAL SUMMARY PRINTOUT
# ═══════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("  FINAL SUMMARY")
print("=" * 60)

best_reg = reg_df.iloc[0]
best_clf = clf_df.iloc[0]
print(f"\n  Best REGRESSION model : {best_reg['Model']}")
print(f"    Validation RMSE     : {best_reg['RMSE']}")
print(f"    Validation MAE      : {best_reg['MAE']}")
print(f"    5-Fold CV RMSE      : {cv_reg_rmse.mean():.4f} ± {cv_reg_rmse.std():.4f}")

print(f"\n  Best CLASSIFICATION model : {best_clf['Model']}")
print(f"    Validation Accuracy : {best_clf['Accuracy']}")
print(f"    Validation F1       : {best_clf['F1']}")
print(f"    5-Fold CV F1        : {cv_clf.mean():.4f} ± {cv_clf.std():.4f}")

print("\n  Output files:")
for f in ['regression_leaderboard.png','classification_leaderboard.png',
          'feature_importance.png','confusion_matrix.png',
          'roc_curves.png','cross_validation.png','master_leaderboard.png']:
    print(f"    {OUT}\\{f}")

print("\n  [DONE] Part 2 complete!\n")
