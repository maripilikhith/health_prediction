"""
Train ML models for Heart Disease and Diabetes prediction.
Generates trained models, scalers, and visualization graphs.
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, accuracy_score
import joblib
import os
import warnings
warnings.filterwarnings('ignore')

# Set plotting style
plt.style.use('dark_background')
sns.set_palette("viridis")
GRAPH_DIR = os.path.join(os.path.dirname(__file__), 'static', 'graphs')
MODEL_DIR = os.path.join(os.path.dirname(__file__), 'models')

os.makedirs(GRAPH_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

# Custom colors for dark-theme graphs
COLORS = {
    'primary': '#8B5CF6',
    'secondary': '#06B6D4',
    'accent': '#F59E0B',
    'danger': '#EF4444',
    'success': '#10B981',
    'bg': '#0a0a1a',
    'card': '#1a1a2e',
    'text': '#e2e8f0'
}

def style_plot(fig, ax, title):
    """Apply consistent dark theme styling to plots."""
    fig.patch.set_facecolor(COLORS['bg'])
    ax.set_facecolor(COLORS['card'])
    ax.set_title(title, fontsize=16, fontweight='bold', color=COLORS['text'], pad=15)
    ax.tick_params(colors=COLORS['text'])
    for spine in ax.spines.values():
        spine.set_color('#333355')
    ax.xaxis.label.set_color(COLORS['text'])
    ax.yaxis.label.set_color(COLORS['text'])


# ============================================================
#  HEART DISEASE MODEL
# ============================================================
print("=" * 60)
print("  TRAINING HEART DISEASE MODEL")
print("=" * 60)

# Load data
heart_df = pd.read_csv(os.path.join(os.path.dirname(__file__), 'heart.csv'))
heart_df.columns = heart_df.columns.str.strip()
print(f"Dataset shape: {heart_df.shape}")
print(f"Columns: {list(heart_df.columns)}")
print(f"\nTarget distribution:\n{heart_df['target'].value_counts()}")

# Features and target
heart_features = [c for c in heart_df.columns if c != 'target']
X_heart = heart_df[heart_features].values
y_heart = heart_df['target'].values

# Scale features
heart_scaler = StandardScaler()
X_heart_scaled = heart_scaler.fit_transform(X_heart)

# Split data
X_train_h, X_test_h, y_train_h, y_test_h = train_test_split(
    X_heart_scaled, y_heart, test_size=0.2, random_state=42, stratify=y_heart
)

# Train Random Forest
heart_model = RandomForestClassifier(
    n_estimators=200, max_depth=10, min_samples_split=5,
    min_samples_leaf=2, random_state=42, n_jobs=-1
)
heart_model.fit(X_train_h, y_train_h)

# Evaluate
y_pred_h = heart_model.predict(X_test_h)
heart_accuracy = accuracy_score(y_test_h, y_pred_h)
print(f"\nHeart Model Accuracy: {heart_accuracy:.4f}")
print(f"\nClassification Report:\n{classification_report(y_test_h, y_pred_h)}")

# Cross-validation
cv_scores_h = cross_val_score(heart_model, X_heart_scaled, y_heart, cv=5)
print(f"Cross-validation scores: {cv_scores_h}")
print(f"Mean CV Accuracy: {cv_scores_h.mean():.4f} (+/- {cv_scores_h.std():.4f})")

# Feature importance
heart_importance = pd.Series(heart_model.feature_importances_, index=heart_features).sort_values(ascending=False)
print(f"\nFeature Importance (Heart):\n{heart_importance}")

# Save model and scaler
joblib.dump(heart_model, os.path.join(MODEL_DIR, 'heart_model.pkl'))
joblib.dump(heart_scaler, os.path.join(MODEL_DIR, 'heart_scaler.pkl'))
joblib.dump(heart_features, os.path.join(MODEL_DIR, 'heart_features.pkl'))
joblib.dump(heart_importance, os.path.join(MODEL_DIR, 'heart_importance.pkl'))
print("Heart model saved!")

# ----- HEART GRAPHS -----

# 1. Feature Importance
fig, ax = plt.subplots(figsize=(10, 6))
colors = plt.cm.viridis(np.linspace(0.3, 0.9, len(heart_importance)))
bars = ax.barh(range(len(heart_importance)), heart_importance.values, color=colors)
ax.set_yticks(range(len(heart_importance)))
ax.set_yticklabels(heart_importance.index, fontsize=11)
ax.set_xlabel('Importance Score', fontsize=12)
style_plot(fig, ax, 'Heart Disease — Feature Importance')
ax.invert_yaxis()
plt.tight_layout()
plt.savefig(os.path.join(GRAPH_DIR, 'heart_feature_importance.png'), dpi=150, bbox_inches='tight',
            facecolor=COLORS['bg'], edgecolor='none')
plt.close()

# 2. Correlation Heatmap
fig, ax = plt.subplots(figsize=(12, 9))
corr = heart_df.corr(numeric_only=True)
mask = np.triu(np.ones_like(corr, dtype=bool))
cmap = sns.diverging_palette(250, 30, l=65, s=90, as_cmap=True)
sns.heatmap(corr, mask=mask, cmap=cmap, annot=True, fmt='.2f', linewidths=0.5,
            ax=ax, cbar_kws={'shrink': 0.8}, annot_kws={'size': 8},
            square=True, vmin=-1, vmax=1)
style_plot(fig, ax, 'Heart Disease — Correlation Heatmap')
plt.tight_layout()
plt.savefig(os.path.join(GRAPH_DIR, 'heart_correlation.png'), dpi=150, bbox_inches='tight',
            facecolor=COLORS['bg'], edgecolor='none')
plt.close()

# 3. Target Distribution
fig, ax = plt.subplots(figsize=(8, 6))
counts = heart_df['target'].value_counts()
wedges, texts, autotexts = ax.pie(counts, labels=['No Disease', 'Disease'],
    autopct='%1.1f%%', colors=[COLORS['success'], COLORS['danger']],
    startangle=90, pctdistance=0.85, explode=(0.05, 0.05),
    textprops={'color': COLORS['text'], 'fontsize': 13})
for t in autotexts:
    t.set_fontsize(12)
    t.set_fontweight('bold')
centre_circle = plt.Circle((0, 0), 0.60, fc=COLORS['bg'])
ax.add_artist(centre_circle)
style_plot(fig, ax, 'Heart Disease — Target Distribution')
plt.tight_layout()
plt.savefig(os.path.join(GRAPH_DIR, 'heart_target_distribution.png'), dpi=150, bbox_inches='tight',
            facecolor=COLORS['bg'], edgecolor='none')
plt.close()

# 4. Age vs Target (violin plot)
fig, ax = plt.subplots(figsize=(10, 6))
parts = ax.violinplot([heart_df[heart_df['target'] == 0]['Age'].values,
                        heart_df[heart_df['target'] == 1]['Age'].values],
                       positions=[0, 1], showmeans=True, showmedians=True)
for i, pc in enumerate(parts['bodies']):
    pc.set_facecolor([COLORS['success'], COLORS['danger']][i])
    pc.set_alpha(0.7)
parts['cmeans'].set_color(COLORS['accent'])
parts['cmedians'].set_color(COLORS['text'])
parts['cmins'].set_color(COLORS['text'])
parts['cmaxes'].set_color(COLORS['text'])
parts['cbars'].set_color(COLORS['text'])
ax.set_xticks([0, 1])
ax.set_xticklabels(['No Disease', 'Disease'], fontsize=12)
ax.set_ylabel('Age', fontsize=12)
style_plot(fig, ax, 'Heart Disease — Age Distribution by Target')
plt.tight_layout()
plt.savefig(os.path.join(GRAPH_DIR, 'heart_age_vs_target.png'), dpi=150, bbox_inches='tight',
            facecolor=COLORS['bg'], edgecolor='none')
plt.close()

# 5. Box plots of key features
top4 = heart_importance.head(4).index.tolist()
fig, axes = plt.subplots(2, 2, figsize=(12, 10))
fig.patch.set_facecolor(COLORS['bg'])
for i, feat in enumerate(top4):
    ax = axes[i // 2][i % 2]
    data_0 = heart_df[heart_df['target'] == 0][feat]
    data_1 = heart_df[heart_df['target'] == 1][feat]
    bp = ax.boxplot([data_0, data_1], patch_artist=True, labels=['No Disease', 'Disease'],
                     widths=0.6, notch=True)
    bp['boxes'][0].set_facecolor(COLORS['success'])
    bp['boxes'][1].set_facecolor(COLORS['danger'])
    for element in ['whiskers', 'fliers', 'means', 'medians', 'caps']:
        plt.setp(bp[element], color=COLORS['text'])
    style_plot(fig, ax, feat)
plt.suptitle('Heart Disease — Key Features by Target', fontsize=18, fontweight='bold',
             color=COLORS['text'], y=1.02)
plt.tight_layout()
plt.savefig(os.path.join(GRAPH_DIR, 'heart_boxplots.png'), dpi=150, bbox_inches='tight',
            facecolor=COLORS['bg'], edgecolor='none')
plt.close()

print("Heart graphs saved!")


# ============================================================
#  DIABETES MODEL
# ============================================================
print("\n" + "=" * 60)
print("  TRAINING DIABETES MODEL")
print("=" * 60)

# Load data
diabetes_df = pd.read_csv(os.path.join(os.path.dirname(__file__), 'diabetes.csv'))
diabetes_df.columns = diabetes_df.columns.str.strip()
print(f"Dataset shape: {diabetes_df.shape}")
print(f"Columns: {list(diabetes_df.columns)}")
print(f"\nTarget distribution:\n{diabetes_df['Outcome'].value_counts()}")

# Features and target
diabetes_features = [c for c in diabetes_df.columns if c != 'Outcome']
X_diab = diabetes_df[diabetes_features].values
y_diab = diabetes_df['Outcome'].values

# Scale features
diabetes_scaler = StandardScaler()
X_diab_scaled = diabetes_scaler.fit_transform(X_diab)

# Split data
X_train_d, X_test_d, y_train_d, y_test_d = train_test_split(
    X_diab_scaled, y_diab, test_size=0.2, random_state=42, stratify=y_diab
)

# Train Random Forest
diabetes_model = RandomForestClassifier(
    n_estimators=200, max_depth=10, min_samples_split=5,
    min_samples_leaf=2, random_state=42, n_jobs=-1
)
diabetes_model.fit(X_train_d, y_train_d)

# Evaluate
y_pred_d = diabetes_model.predict(X_test_d)
diabetes_accuracy = accuracy_score(y_test_d, y_pred_d)
print(f"\nDiabetes Model Accuracy: {diabetes_accuracy:.4f}")
print(f"\nClassification Report:\n{classification_report(y_test_d, y_pred_d)}")

# Cross-validation
cv_scores_d = cross_val_score(diabetes_model, X_diab_scaled, y_diab, cv=5)
print(f"Cross-validation scores: {cv_scores_d}")
print(f"Mean CV Accuracy: {cv_scores_d.mean():.4f} (+/- {cv_scores_d.std():.4f})")

# Feature importance
diabetes_importance = pd.Series(diabetes_model.feature_importances_, index=diabetes_features).sort_values(ascending=False)
print(f"\nFeature Importance (Diabetes):\n{diabetes_importance}")

# Save model and scaler
joblib.dump(diabetes_model, os.path.join(MODEL_DIR, 'diabetes_model.pkl'))
joblib.dump(diabetes_scaler, os.path.join(MODEL_DIR, 'diabetes_scaler.pkl'))
joblib.dump(diabetes_features, os.path.join(MODEL_DIR, 'diabetes_features.pkl'))
joblib.dump(diabetes_importance, os.path.join(MODEL_DIR, 'diabetes_importance.pkl'))
print("Diabetes model saved!")

# ----- DIABETES GRAPHS -----

# 1. Feature Importance
fig, ax = plt.subplots(figsize=(10, 6))
colors = plt.cm.plasma(np.linspace(0.3, 0.9, len(diabetes_importance)))
ax.barh(range(len(diabetes_importance)), diabetes_importance.values, color=colors)
ax.set_yticks(range(len(diabetes_importance)))
ax.set_yticklabels(diabetes_importance.index, fontsize=11)
ax.set_xlabel('Importance Score', fontsize=12)
style_plot(fig, ax, 'Diabetes — Feature Importance')
ax.invert_yaxis()
plt.tight_layout()
plt.savefig(os.path.join(GRAPH_DIR, 'diabetes_feature_importance.png'), dpi=150, bbox_inches='tight',
            facecolor=COLORS['bg'], edgecolor='none')
plt.close()

# 2. Correlation Heatmap
fig, ax = plt.subplots(figsize=(10, 8))
corr = diabetes_df.corr(numeric_only=True)
mask = np.triu(np.ones_like(corr, dtype=bool))
cmap = sns.diverging_palette(290, 50, l=65, s=90, as_cmap=True)
sns.heatmap(corr, mask=mask, cmap=cmap, annot=True, fmt='.2f', linewidths=0.5,
            ax=ax, cbar_kws={'shrink': 0.8}, annot_kws={'size': 9},
            square=True, vmin=-1, vmax=1)
style_plot(fig, ax, 'Diabetes — Correlation Heatmap')
plt.tight_layout()
plt.savefig(os.path.join(GRAPH_DIR, 'diabetes_correlation.png'), dpi=150, bbox_inches='tight',
            facecolor=COLORS['bg'], edgecolor='none')
plt.close()

# 3. Target Distribution
fig, ax = plt.subplots(figsize=(8, 6))
counts = diabetes_df['Outcome'].value_counts()
wedges, texts, autotexts = ax.pie(counts, labels=['No Diabetes', 'Diabetes'],
    autopct='%1.1f%%', colors=[COLORS['success'], COLORS['accent']],
    startangle=90, pctdistance=0.85, explode=(0.05, 0.05),
    textprops={'color': COLORS['text'], 'fontsize': 13})
for t in autotexts:
    t.set_fontsize(12)
    t.set_fontweight('bold')
centre_circle = plt.Circle((0, 0), 0.60, fc=COLORS['bg'])
ax.add_artist(centre_circle)
style_plot(fig, ax, 'Diabetes — Outcome Distribution')
plt.tight_layout()
plt.savefig(os.path.join(GRAPH_DIR, 'diabetes_target_distribution.png'), dpi=150, bbox_inches='tight',
            facecolor=COLORS['bg'], edgecolor='none')
plt.close()

# 4. Glucose vs Outcome (violin plot)
fig, ax = plt.subplots(figsize=(10, 6))
parts = ax.violinplot([diabetes_df[diabetes_df['Outcome'] == 0]['Glucose'].values,
                        diabetes_df[diabetes_df['Outcome'] == 1]['Glucose'].values],
                       positions=[0, 1], showmeans=True, showmedians=True)
for i, pc in enumerate(parts['bodies']):
    pc.set_facecolor([COLORS['success'], COLORS['accent']][i])
    pc.set_alpha(0.7)
parts['cmeans'].set_color(COLORS['danger'])
parts['cmedians'].set_color(COLORS['text'])
parts['cmins'].set_color(COLORS['text'])
parts['cmaxes'].set_color(COLORS['text'])
parts['cbars'].set_color(COLORS['text'])
ax.set_xticks([0, 1])
ax.set_xticklabels(['No Diabetes', 'Diabetes'], fontsize=12)
ax.set_ylabel('Glucose Level', fontsize=12)
style_plot(fig, ax, 'Diabetes — Glucose Distribution by Outcome')
plt.tight_layout()
plt.savefig(os.path.join(GRAPH_DIR, 'diabetes_glucose_vs_target.png'), dpi=150, bbox_inches='tight',
            facecolor=COLORS['bg'], edgecolor='none')
plt.close()

# 5. Box plots of key features
top4_d = diabetes_importance.head(4).index.tolist()
fig, axes = plt.subplots(2, 2, figsize=(12, 10))
fig.patch.set_facecolor(COLORS['bg'])
for i, feat in enumerate(top4_d):
    ax = axes[i // 2][i % 2]
    data_0 = diabetes_df[diabetes_df['Outcome'] == 0][feat]
    data_1 = diabetes_df[diabetes_df['Outcome'] == 1][feat]
    bp = ax.boxplot([data_0, data_1], patch_artist=True, labels=['No Diabetes', 'Diabetes'],
                     widths=0.6, notch=True)
    bp['boxes'][0].set_facecolor(COLORS['success'])
    bp['boxes'][1].set_facecolor(COLORS['accent'])
    for element in ['whiskers', 'fliers', 'means', 'medians', 'caps']:
        plt.setp(bp[element], color=COLORS['text'])
    style_plot(fig, ax, feat)
plt.suptitle('Diabetes — Key Features by Outcome', fontsize=18, fontweight='bold',
             color=COLORS['text'], y=1.02)
plt.tight_layout()
plt.savefig(os.path.join(GRAPH_DIR, 'diabetes_boxplots.png'), dpi=150, bbox_inches='tight',
            facecolor=COLORS['bg'], edgecolor='none')
plt.close()

print("Diabetes graphs saved!")

# Save accuracy info for the Flask app
info = {
    'heart_accuracy': float(heart_accuracy),
    'heart_cv_mean': float(cv_scores_h.mean()),
    'diabetes_accuracy': float(diabetes_accuracy),
    'diabetes_cv_mean': float(cv_scores_d.mean()),
}
joblib.dump(info, os.path.join(MODEL_DIR, 'model_info.pkl'))

print("\n" + "=" * 60)
print("  ALL MODELS AND GRAPHS GENERATED SUCCESSFULLY!")
print("=" * 60)
