##objectives
#1: Calculate fatality rate and basic stats (mean, median, std) for states.
#2: Show road deaths distribution using a pie chart.
#3: Analyze road deaths distribution using histogram and KDE.
#4: Check relation between cases and deaths using correlation and scatter plot.
#5: Predict road deaths using Linear Regression and evaluate the model.
#6: Show relationships between all accident data using a heatmap.


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error

# ================================================================
# DATA LOADING & PREPROCESSING
# ================================================================

data = pd.read_csv(r"C:\Users\Saruti Shreya\OneDrive\Desktop\Powerbi\ADSI_Table_2022.csv")

# Rename columns
data.columns = [
    'sl_no', 'name',
    'road_cases', 'road_injured', 'road_died',
    'rail_cases', 'rail_injured', 'rail_died',
    'crossing_cases', 'crossing_injured', 'crossing_died',
    'total_cases', 'total_injured', 'total_died'
]

# Remove summary/total rows
remove_rows = ['Total (States)', 'Total (UTs)', 'Total (All India)', 'Total (Cities)']
data = data[~data['name'].isin(remove_rows)].copy()

# Clean sl_no column
data['sl_no'] = pd.to_numeric(data['sl_no'], errors='coerce')
data.dropna(subset=['sl_no'], inplace=True)
data['sl_no'] = data['sl_no'].astype(int)
data.reset_index(drop=True, inplace=True)

# Add Region column
data['Region'] = data['sl_no'].apply(
    lambda x: 'State' if x <= 28 else ('UT' if x <= 36 else 'City')
)

# Handle missing values
data["road_cases"] = data["road_cases"].fillna(data["road_cases"].mean())
data["road_died"] = data["road_died"].fillna(data["road_died"].mean())
data["road_injured"] = data["road_injured"].fillna(data["road_injured"].mean())

print("=" * 60)
print("DATA LOADED SUCCESSFULLY")
print("=" * 60)
print(f"Total Rows: {len(data)}")
print(f"Columns: {list(data.columns)}")
print(f"Regions: {data['Region'].unique()}")
print()

# ================================================================
# OBJECTIVE 1: NUMPY CALCULATIONS + GRAPH
# ================================================================

print("=" * 60)
print("OBJECTIVE 1: NumPy Calculations - Fatality Rate Analysis")
print("=" * 60)

# Calculate Fatality Rate using NumPy
data['Fatality_Rate'] = np.where(
    data['road_cases'] > 0,
    np.round((data['road_died'] / data['road_cases']) * 100, 2),
    0
)

# Filter only States
states_data = data[data['Region'] == 'State'].copy()
fatality_rates = states_data['Fatality_Rate'].values

# NumPy Statistical Calculations
print(f" Fatality Rate Statistics (States only):")
print(f"   Mean  : {np.mean(fatality_rates):.2f}%")
print(f"   Median: {np.median(fatality_rates):.2f}%")
print(f"   Std   : {np.std(fatality_rates):.2f}%")
print(f"   Min   : {np.min(fatality_rates):.2f}%")
print(f"   Max   : {np.max(fatality_rates):.2f}%")

# Top 5 dangerous states
print(f"\nTOP 5 DANGEROUS STATES (Highest Fatality Rate):")
top_dangerous = states_data.nlargest(5, 'Fatality_Rate')[['name', 'road_died', 'road_cases', 'Fatality_Rate']]
print(top_dangerous.to_string(index=False))

#  Bar Chart - Fatality Rate by State
plt.figure(figsize=(14, 6))
plt.bar(states_data['name'], states_data['Fatality_Rate'], 
        color='crimson', alpha=0.7, edgecolor='black')
plt.title("OBJECTIVE 1: Road Accident Fatality Rate by Indian State", 
          fontsize=14, fontweight='bold')
plt.xlabel("Indian States", fontsize=12)
plt.ylabel("Fatality Rate (%)", fontsize=12)
plt.xticks(rotation=90, fontsize=8)
plt.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.show()


# ================================================================
# OBJECTIVE 2: DATA VISUALIZATION - Pie Chart
# (CO3: Data visualization using Matplotlib/Seaborn)
# ================================================================

print("=" * 60)
print("OBJECTIVE 2: Data Visualization - Regional Distribution")
print("=" * 60)

region_deaths = data.groupby("Region")["road_died"].sum()
print(f"Road Deaths by Region:")
print(region_deaths)

# GRAPH 2: Pie Chart
plt.figure(figsize=(8, 8))
colors = ['#ff9999', '#66b3ff', '#99ff99']
explode = (0.05, 0, 0)  # Explode States slice

plt.pie(region_deaths, 
        labels=region_deaths.index, 
        autopct='%1.1f%%',
        colors=colors,
        explode=explode,
        shadow=True,
        startangle=90,
        textprops={'fontsize': 12, 'fontweight': 'bold'})
plt.title("OBJECTIVE 2: Road Deaths Distribution by Region", 
          fontsize=14, fontweight='bold')
plt.axis('equal')
plt.tight_layout()
plt.show()

# ================================================================
# OBJECTIVE 3: EDA - Histogram with KDE
# ================================================================

print("=" * 60)
print("OBJECTIVE 3: EDA - Distribution Analysis")
print("=" * 60)

# Summary Statistics
print("Summary Statistics for Road Deaths:")
print(data['road_died'].describe().round(2))

# Skewness
skewness = data['road_died'].skew()
print(f"\nSkewness: {skewness:.2f} (Positive skew = right-tailed distribution)")

# GRAPH 3: Histogram with KDE
plt.figure(figsize=(10, 6))
sns.histplot(data["road_died"], kde=True, color='green', bins=25, edgecolor='black')
plt.title("OBJECTIVE 3: Distribution of Road Accident Deaths", 
          fontsize=14, fontweight='bold')
plt.xlabel("Number of Road Deaths", fontsize=12)
plt.ylabel("Frequency", fontsize=12)
plt.axvline(data['road_died'].mean(), color='red', linestyle='--', 
            label=f"Mean: {data['road_died'].mean():.0f}")
plt.axvline(data['road_died'].median(), color='blue', linestyle='--', 
            label=f"Median: {data['road_died'].median():.0f}")
plt.legend()
plt.tight_layout()
plt.show()


# ================================================================
# OBJECTIVE 4: CORRELATION + SCATTER PLOT with REGRESSION LINE
# ================================================================

print("=" * 60)
print("OBJECTIVE 4: Correlation & Regression Analysis")
print("=" * 60)

# Calculate correlation
correlation = data['road_cases'].corr(data['road_died'])
print(f" Pearson Correlation between Road Cases and Road Deaths: {correlation:.4f}")
print(f" Interpretation: {'Strong positive' if correlation > 0.7 else 'Moderate positive' if correlation > 0.5 else 'Weak'} correlation")

# GRAPH 4: Scatter Plot with Regression Line
plt.figure(figsize=(10, 6))
sns.regplot(x=data["road_cases"], 
            y=data["road_died"],
            scatter_kws={'alpha': 0.4, 'color': 'steelblue'},
            line_kws={'color': 'red', 'linewidth': 2},
            ci=None)
plt.title("OBJECTIVE 4: Road Cases vs Road Deaths (with Regression Line)", 
          fontsize=14, fontweight='bold')
plt.xlabel("Number of Road Cases", fontsize=12)
plt.ylabel("Number of Road Deaths", fontsize=12)
plt.annotate(f'Correlation: {correlation:.3f}', 
             xy=(0.05, 0.95), xycoords='axes fraction',
             fontsize=12, bbox=dict(boxstyle="round", facecolor='wheat'))
plt.tight_layout()
plt.show()


# ================================================================
# OBJECTIVE 5: LINEAR REGRESSION MODEL + EVALUATION
# ================================================================

print("=" * 60)
print("OBJECTIVE 5: Linear Regression Model for Prediction")
print("=" * 60)

# Prepare data for modeling
X = data[["road_cases"]]
y = data["road_died"]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print(f"Training set size: {len(X_train)} rows")
print(f"Test set size: {len(X_test)} rows")

# Train model
model = LinearRegression()
model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

# Model coefficients
print(f"\n Regression Equation:")
print(f"   Road Deaths = {model.coef_[0]:.4f} × (Road Cases) + {model.intercept_:.2f}")

# Evaluation metrics
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print(f"\nModel Evaluation Metrics:")
print(f"   R² Score  : {r2:.4f} ({r2*100:.1f}% variance explained)")
print(f"   MSE       : {mse:.2f}")
print(f"   RMSE      : {rmse:.2f}")
print(f"   MAE       : {mae:.2f}")

#  GRAPH 5: Actual vs Predicted
plt.figure(figsize=(8, 6))
plt.scatter(y_test, y_pred, alpha=0.5, color='darkorange', s=60, edgecolor='black')
plt.plot([y_test.min(), y_test.max()], 
         [y_test.min(), y_test.max()], 
         color='red', linewidth=2, linestyle='--', label='Perfect Prediction')
plt.title("OBJECTIVE 5: Actual vs Predicted Road Deaths", 
          fontsize=14, fontweight='bold')
plt.xlabel("Actual Deaths", fontsize=12)
plt.ylabel("Predicted Deaths", fontsize=12)
plt.legend()
plt.grid(alpha=0.3)
plt.annotate(f'R² = {r2:.3f}\nMAE = {mae:.1f}', 
             xy=(0.05, 0.95), xycoords='axes fraction',
             fontsize=11, bbox=dict(boxstyle="round", facecolor='lightyellow'))
plt.tight_layout()
plt.show()


# ================================================================
# BONUS: Correlation Heatmap 
# ================================================================

print("=" * 60)
print("Correlation Heatmap")
print("=" * 60)

# Select numeric columns for correlation
numeric_cols = ['road_cases', 'road_injured', 'road_died', 'rail_cases', 
                'rail_injured', 'rail_died', 'total_cases', 'total_died']
corr_matrix = data[numeric_cols].corr()

plt.figure(figsize=(10, 8))
sns.heatmap(corr_matrix, 
            annot=True, 
            fmt=".2f", 
            cmap="coolwarm", 
            linewidths=0.5,
            square=True,
            cbar_kws={"shrink": 0.8})
plt.title("Correlation Heatmap: Road & Rail Accident Metrics", 
          fontsize=14, fontweight='bold')
plt.tight_layout()
plt.show()
