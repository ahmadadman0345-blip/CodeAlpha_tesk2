"""
CodeAlpha Internship — Task 2: Exploratory Data Analysis (EDA)
Dataset: Titanic (via Seaborn)
Author: CodeAlpha Intern
"""

import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy import stats
import warnings
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
# 1. LOAD DATA
# ─────────────────────────────────────────────
df = sns.load_dataset("titanic")
print("=" * 60)
print("TASK 2: EXPLORATORY DATA ANALYSIS — TITANIC DATASET")
print("=" * 60)

# ─────────────────────────────────────────────
# 2. BASIC STRUCTURE
# ─────────────────────────────────────────────
print("\n📦 Dataset Shape:", df.shape)
print("\n📋 Column Info:")
print(df.dtypes)
print("\n🔢 First 5 Rows:")
print(df.head())

# ─────────────────────────────────────────────
# 3. MISSING VALUES
# ─────────────────────────────────────────────
print("\n\n❌ Missing Values:")
missing = df.isnull().sum()
missing_pct = (missing / len(df) * 100).round(2)
missing_df = pd.DataFrame({"Missing Count": missing, "Missing %": missing_pct})
print(missing_df[missing_df["Missing Count"] > 0])

# ─────────────────────────────────────────────
# 4. STATISTICAL SUMMARY
# ─────────────────────────────────────────────
print("\n\n📊 Statistical Summary (Numerical Columns):")
print(df[["age", "fare", "sibsp", "parch"]].describe().round(2))

# ─────────────────────────────────────────────
# 5. SURVIVAL ANALYSIS
# ─────────────────────────────────────────────
print("\n\n🎯 Survival Rate:")
survival_rate = df["survived"].mean() * 100
print(f"  Overall Survival Rate: {survival_rate:.2f}%")

print("\n  Survival by Sex:")
print(df.groupby("sex")["survived"].mean().mul(100).round(2).rename("Survival Rate (%)"))

print("\n  Survival by Passenger Class:")
print(df.groupby("pclass")["survived"].mean().mul(100).round(2).rename("Survival Rate (%)"))

print("\n  Survival by Embarkation Town:")
print(df.groupby("embark_town")["survived"].mean().mul(100).round(2).rename("Survival Rate (%)"))

# ─────────────────────────────────────────────
# 6. HYPOTHESIS TESTING
# ─────────────────────────────────────────────
print("\n\n🔬 Hypothesis Tests:")

# H1: Age difference between survivors and non-survivors
survivors_age = df[df["survived"] == 1]["age"].dropna()
non_survivors_age = df[df["survived"] == 0]["age"].dropna()
t_stat, p_val = stats.ttest_ind(survivors_age, non_survivors_age)
print(f"\n  H1 — Age vs Survival (T-Test):")
print(f"     Survivors avg age:     {survivors_age.mean():.2f}")
print(f"     Non-survivors avg age: {non_survivors_age.mean():.2f}")
print(f"     t-statistic: {t_stat:.4f}, p-value: {p_val:.4f}")
print(f"     Result: {'Significant difference ✅' if p_val < 0.05 else 'No significant difference ❌'}")

# H2: Fare difference between survivors and non-survivors
survivors_fare = df[df["survived"] == 1]["fare"].dropna()
non_survivors_fare = df[df["survived"] == 0]["fare"].dropna()
t_stat2, p_val2 = stats.ttest_ind(survivors_fare, non_survivors_fare)
print(f"\n  H2 — Fare vs Survival (T-Test):")
print(f"     Survivors avg fare:     ${survivors_fare.mean():.2f}")
print(f"     Non-survivors avg fare: ${non_survivors_fare.mean():.2f}")
print(f"     t-statistic: {t_stat2:.4f}, p-value: {p_val2:.4f}")
print(f"     Result: {'Significant difference ✅' if p_val2 < 0.05 else 'No significant difference ❌'}")

# H3: Chi-square test — Sex vs Survival
contingency = pd.crosstab(df["sex"], df["survived"])
chi2, p_chi, dof, expected = stats.chi2_contingency(contingency)
print(f"\n  H3 — Sex vs Survival (Chi-Square Test):")
print(f"     Chi2: {chi2:.4f}, p-value: {p_chi:.6f}")
print(f"     Result: {'Significant association ✅' if p_chi < 0.05 else 'No significant association ❌'}")

# ─────────────────────────────────────────────
# 7. ANOMALIES & OUTLIERS
# ─────────────────────────────────────────────
print("\n\n⚠️  Outlier Detection (IQR Method):")
for col in ["age", "fare"]:
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1
    outliers = df[(df[col] < Q1 - 1.5 * IQR) | (df[col] > Q3 + 1.5 * IQR)]
    print(f"  {col.title()}: {len(outliers)} outliers detected")

# ─────────────────────────────────────────────
# 8. CORRELATION
# ─────────────────────────────────────────────
print("\n\n🔗 Correlation with Survival:")
numeric_df = df[["survived", "pclass", "age", "sibsp", "parch", "fare"]].dropna()
corr = numeric_df.corr()["survived"].drop("survived").sort_values(ascending=False)
print(corr.round(4))

print("\n\n✅ EDA Complete. Results saved.")
