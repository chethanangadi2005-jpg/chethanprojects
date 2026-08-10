import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
import warnings
warnings.filterwarnings('ignore')

OUTPUT_DIR = r"C:\Users\chethan\.gemini\antigravity-ide\scratch\imdb_analysis"
DATA_PATH  = r"C:\Users\chethan\Downloads\top_1000.txt"

# =============================================================
# LOAD DATA
# =============================================================
df = pd.read_csv(DATA_PATH)
print("=" * 55)
print("RAW DATA SUMMARY")
print("=" * 55)
print(f"Shape : {df.shape}")
print(f"\nColumns:\n{list(df.columns)}")
print(f"\nFirst 3 rows:\n{df.head(3).to_string()}")
print(f"\nMissing values:\n{df.isnull().sum()}")

# =============================================================
# DATA CLEANING  (mirrors the R script logic)
# =============================================================
data = df.rename(columns={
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

# Parse numeric columns
data['duration']   = data['duration_raw'].str.extract(r'(\d+)').astype(float)
data['gross']      = pd.to_numeric(data['gross_raw'].str.replace(',', '', regex=False), errors='coerce') / 1e6
data['title_year'] = pd.to_numeric(data['title_year'], errors='coerce')
data['budget']     = pd.to_numeric(data['meta_score'], errors='coerce')   # proxy for budget

# Keep only rows with a valid IMDB score
data = data[data['IMDB_score'].notna()].copy()

# Impute missing values with column mean / median
data['gross']      = data['gross'].fillna(data['gross'].mean())
data['budget']     = data['budget'].fillna(data['budget'].mean())
data['duration']   = data['duration'].fillna(data['duration'].mean())
data['title_year'] = data['title_year'].fillna(data['title_year'].median())

# Genre: keep only the first genre listed
data['genre'] = data['genres'].str.split(',').str[0].str.strip()

# Group rare genres (<=10 movies) into 'Other'
genre_counts = data['genre'].value_counts()
data['genre'] = data['genre'].apply(lambda g: g if genre_counts.get(g, 0) > 10 else 'Other')

# Certificate / rating: group rare values into 'Other'
RARE_RATINGS = {'Not Rated', 'Unrated', 'Passed', 'Approved', 'TV-PG', 'TV-14', 'TV-MA', 'GP', 'X'}
rating_counts = data['content_rating'].value_counts()
data['rating'] = data['content_rating'].apply(
    lambda r: 'Other' if (pd.isna(r) or r in RARE_RATINGS or rating_counts.get(r, 0) <= 10) else r
)

# Expensive flag: above avg gross within rating group
data['avg_gross'] = data.groupby('rating')['gross'].transform('mean')
data['expensive'] = (data['gross'] > data['avg_gross']).map({True: 'YES', False: 'NO'})

# Final selection
data_clean = data[['movie_title', 'gross', 'budget', 'title_year',
                    'duration', 'genre', 'rating', 'expensive',
                    'IMDB_score', 'no_of_votes']].copy()

print("\n" + "=" * 55)
print("CLEANED DATA SUMMARY")
print("=" * 55)
print(data_clean.describe())
print(f"\nGenre counts:\n{data_clean['genre'].value_counts()}")
print(f"\nRating counts:\n{data_clean['rating'].value_counts()}")

# =============================================================
# HELPER: Build feature matrix  (numeric + optional rating OHE)
# =============================================================
NUM_FEATS = ['gross', 'title_year', 'budget']

def build_X(df_in, include_rating=False, include_interaction=False,
            rating_categories=None, interaction_categories=None):
    X = df_in[NUM_FEATS].copy()
    if include_rating or include_interaction:
        # Build base dummies
        dummies = pd.get_dummies(df_in['rating'], prefix='rating', drop_first=True)
        if rating_categories is not None:
            for col in rating_categories:
                if col not in dummies.columns:
                    dummies[col] = 0
            dummies = dummies[rating_categories]
        X = pd.concat([X, dummies], axis=1)
        if include_interaction:
            # interaction_categories lists the DUMMY column names (e.g. "rating_G")
            # so we compute gross * dummy directly — no double-prefixing
            cols_for_interaction = interaction_categories if interaction_categories is not None \
                                   else list(dummies.columns)
            for col in cols_for_interaction:
                inter_col = f'gross_x_{col}'
                if col in X.columns:
                    X[inter_col] = X['gross'] * X[col]
                else:
                    X[inter_col] = 0.0
    return X

# =============================================================
# FULL-DATA MODELS  (for interpretation)
# =============================================================
y_all = data_clean['IMDB_score'].values

X1_all = build_X(data_clean)
model1 = LinearRegression().fit(X1_all, y_all)

dummy_cats_all = pd.get_dummies(data_clean['rating'], prefix='rating', drop_first=True).columns.tolist()
X2_all = build_X(data_clean, include_rating=True)
model2 = LinearRegression().fit(X2_all, y_all)

X3_all = build_X(data_clean, include_rating=True, include_interaction=True)
model3 = LinearRegression().fit(X3_all, y_all)

def print_model_summary(model, X, y, name):
    y_pred = model.predict(X)
    ss_res = np.sum((y - y_pred) ** 2)
    ss_tot = np.sum((y - y.mean()) ** 2)
    r2     = 1 - ss_res / ss_tot
    rmse   = np.sqrt(mean_squared_error(y, y_pred))
    print(f"\n{'='*55}")
    print(f"{name}")
    print(f"{'='*55}")
    print(f"  R²   : {r2:.4f}")
    print(f"  RMSE : {rmse:.4f}")
    print(f"  Intercept : {model.intercept_:.4f}")
    coef_df = pd.DataFrame({'Feature': X.columns, 'Coefficient': model.coef_})
    print(f"\n  Coefficients:\n{coef_df.to_string(index=False)}")

print_model_summary(model1, X1_all, y_all, "MODEL 1: Numeric predictors only (full data)")
print_model_summary(model2, X2_all, y_all, "MODEL 2: + Rating categorical (full data)")
print_model_summary(model3, X3_all, y_all, "MODEL 3: + gross*rating interaction (full data)")

# =============================================================
# SINGLE-ROW PREDICTION  ("I Love Data Mining")
# =============================================================
print("\n" + "="*55)
print("PREDICTIONS FOR 'I Love Data Mining'")
print("="*55)

dm_num = pd.DataFrame({'gross': [1000.0], 'title_year': [2023.0], 'budget': [75.0]})
est1 = model1.predict(dm_num)[0]
print(f"  Model 1 predicted IMDB score: {est1:.2f}")

dm_rated = dm_num.copy()
dm_rated['rating'] = 'A'
dm_full_df = data_clean.copy()
dm_full_df = pd.concat([dm_full_df, pd.DataFrame({'movie_title':['dm'], 'gross':[1000.0],
    'budget':[75.0], 'title_year':[2023.0], 'duration':[120.0], 'genre':['Drama'],
    'rating':['A'], 'expensive':['YES'], 'IMDB_score':[7.0], 'no_of_votes':[1000]})])
# Simpler: just use same rating dummy structure
dm_row2 = pd.DataFrame({'gross': [1000.0], 'title_year': [2023.0], 'budget': [75.0]})
for col in dummy_cats_all:
    dm_row2[col] = 0
# If rating 'A' exists in dummy_cats_all, set it
for col in dummy_cats_all:
    if 'A' in col:
        dm_row2[col] = 1
est2 = model2.predict(dm_row2)[0]
print(f"  Model 2 predicted IMDB score: {est2:.2f}")

# =============================================================
# TRAIN / VALIDATION SPLIT  70 / 30
# =============================================================
np.random.seed(42)
data_train, data_valid = train_test_split(data_clean, test_size=0.30, random_state=42)

print(f"\nTrain rows: {len(data_train)} | Validation rows: {len(data_valid)}")

y_train = data_train['IMDB_score'].values
y_valid = data_valid['IMDB_score'].values

# Build features on TRAIN first, capture rating dummy columns
X1_tr = build_X(data_train)
dummy_cats_train = pd.get_dummies(data_train['rating'], prefix='rating', drop_first=True).columns.tolist()
X2_tr = build_X(data_train, include_rating=True)
X3_tr = build_X(data_train, include_rating=True, include_interaction=True)
# interaction column names are gross_x_<rating_dummy> — strip prefix to get dummy names
inter_dummy_cols = dummy_cats_train  # same dummy columns used to build interactions

# Validation features aligned to training columns
X1_va = build_X(data_valid)
X2_va = build_X(data_valid, include_rating=True, rating_categories=dummy_cats_train)
X3_va = build_X(data_valid, include_rating=True, include_interaction=True,
                rating_categories=dummy_cats_train,
                interaction_categories=inter_dummy_cols)

m1_tr = LinearRegression().fit(X1_tr, y_train)
m2_tr = LinearRegression().fit(X2_tr, y_train)
m3_tr = LinearRegression().fit(X3_tr, y_train)

m1_pred = m1_tr.predict(X1_va)
m2_pred = m2_tr.predict(X2_va)
m3_pred = m3_tr.predict(X3_va)

m1_RMSE = np.sqrt(mean_squared_error(y_valid, m1_pred))
m2_RMSE = np.sqrt(mean_squared_error(y_valid, m2_pred))
m3_RMSE = np.sqrt(mean_squared_error(y_valid, m3_pred))

m1_MAE  = mean_absolute_error(y_valid, m1_pred)
m2_MAE  = mean_absolute_error(y_valid, m2_pred)
m3_MAE  = mean_absolute_error(y_valid, m3_pred)

results = pd.DataFrame({
    'Model': ['Model 1 (numeric only)', 'Model 2 (+ rating)', 'Model 3 (+ gross×rating)'],
    'RMSE' : [round(m1_RMSE, 4), round(m2_RMSE, 4), round(m3_RMSE, 4)],
    'MAE'  : [round(m1_MAE,  4), round(m2_MAE,  4), round(m3_MAE,  4)]
})

print("\n" + "="*55)
print("MODEL COMPARISON ON VALIDATION SET")
print("="*55)
print(results.to_string(index=False))
best = results.loc[results['RMSE'].idxmin(), 'Model']
print(f"\nBest model by RMSE: {best}")

# =============================================================
# PLOTS
# =============================================================
PALETTE = ['#EF5350', '#FFA726', '#66BB6A']

# --- Plot 1: Actual vs Predicted (Model 3) ---
fig, ax = plt.subplots(figsize=(8, 6))
ax.scatter(m3_pred, y_valid, alpha=0.6, color='#2196F3', edgecolors='white', s=60)
lims = [min(m3_pred.min(), y_valid.min()) - 0.1,
        max(m3_pred.max(), y_valid.max()) + 0.1]
ax.plot(lims, lims, 'r--', lw=2, label='Perfect Prediction')
ax.set_xlabel('Predicted IMDB Score', fontsize=12)
ax.set_ylabel('Actual IMDB Score', fontsize=12)
ax.set_title('Model 3: Actual vs Predicted IMDB Scores', fontsize=14, fontweight='bold')
ax.legend()
ax.grid(True, alpha=0.3)
fig.tight_layout()
fig.savefig(f"{OUTPUT_DIR}/actual_vs_predicted_model3.png", dpi=150)
plt.close(fig)
print("\nSaved: actual_vs_predicted_model3.png")

# --- Plot 2: RMSE Comparison Bar Chart ---
fig, ax = plt.subplots(figsize=(7, 5))
bars = ax.bar(['Model 1', 'Model 2', 'Model 3'], results['RMSE'], color=PALETTE, edgecolor='none', width=0.5)
for bar, val in zip(bars, results['RMSE']):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.003,
            f'{val:.4f}', ha='center', va='bottom', fontweight='bold', fontsize=11)
ax.set_ylim(0, results['RMSE'].max() * 1.35)
ax.set_ylabel('RMSE', fontsize=12)
ax.set_title('Validation RMSE — Model Comparison', fontsize=14, fontweight='bold')
ax.grid(True, axis='y', alpha=0.3)
ax.spines[['top','right']].set_visible(False)
fig.tight_layout()
fig.savefig(f"{OUTPUT_DIR}/rmse_comparison.png", dpi=150)
plt.close(fig)
print("Saved: rmse_comparison.png")

# --- Plot 3: IMDB Score Distribution ---
fig, ax = plt.subplots(figsize=(8, 5))
ax.hist(data_clean['IMDB_score'], bins=30, color='#42A5F5', edgecolor='white', linewidth=0.5)
mean_score = data_clean['IMDB_score'].mean()
ax.axvline(mean_score, color='red', linestyle='--', lw=2, label=f'Mean = {mean_score:.2f}')
ax.set_xlabel('IMDB Score', fontsize=12)
ax.set_ylabel('Frequency', fontsize=12)
ax.set_title('Distribution of IMDB Scores — Top 1000 Movies', fontsize=14, fontweight='bold')
ax.legend(fontsize=11)
ax.grid(True, axis='y', alpha=0.3)
ax.spines[['top','right']].set_visible(False)
fig.tight_layout()
fig.savefig(f"{OUTPUT_DIR}/imdb_score_distribution.png", dpi=150)
plt.close(fig)
print("Saved: imdb_score_distribution.png")

# --- Plot 4: Genre vs IMDB Score Boxplot ---
genre_order = (data_clean.groupby('genre')['IMDB_score']
               .median().sort_values(ascending=False).index.tolist())
fig, ax = plt.subplots(figsize=(12, 6))
sns.boxplot(data=data_clean, x='genre', y='IMDB_score', order=genre_order,
            palette='Blues_d', ax=ax,
            flierprops=dict(marker='o', markerfacecolor='#FF7043', alpha=0.5, markersize=4))
ax.set_title('IMDB Score by Genre (Top 1000 Movies)', fontsize=14, fontweight='bold')
ax.set_xlabel('Genre', fontsize=12)
ax.set_ylabel('IMDB Score', fontsize=12)
ax.tick_params(axis='x', rotation=30)
ax.grid(True, axis='y', alpha=0.3)
ax.spines[['top','right']].set_visible(False)
fig.tight_layout()
fig.savefig(f"{OUTPUT_DIR}/genre_vs_imdb.png", dpi=150)
plt.close(fig)
print("Saved: genre_vs_imdb.png")

# --- Plot 5: MAE Comparison ---
fig, ax = plt.subplots(figsize=(7, 5))
bars = ax.bar(['Model 1', 'Model 2', 'Model 3'], results['MAE'], color=PALETTE, edgecolor='none', width=0.5)
for bar, val in zip(bars, results['MAE']):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.002,
            f'{val:.4f}', ha='center', va='bottom', fontweight='bold', fontsize=11)
ax.set_ylim(0, results['MAE'].max() * 1.35)
ax.set_ylabel('MAE', fontsize=12)
ax.set_title('Validation MAE — Model Comparison', fontsize=14, fontweight='bold')
ax.grid(True, axis='y', alpha=0.3)
ax.spines[['top','right']].set_visible(False)
fig.tight_layout()
fig.savefig(f"{OUTPUT_DIR}/mae_comparison.png", dpi=150)
plt.close(fig)
print("Saved: mae_comparison.png")

print("\n" + "="*55)
print("ALL DONE — analysis complete!")
print("="*55)
