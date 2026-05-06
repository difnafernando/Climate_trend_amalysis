import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from statsmodels.tsa.arima.model import ARIMA
import warnings
import os

warnings.filterwarnings('ignore') # Ignores harmless warning messages

# STEP 1: DATA LOADING AND PREPARATION

print("--- Starting Full UK Climate Data Processing ---")

script_dir = os.path.dirname(os.path.abspath(__file__))
terminal_dir = os.getcwd()

countries = ['England', 'Northern Ireland', 'Scotland', 'Wales']
seasons = ['winter', 'spring', 'summer', 'autumn']

temp_dfs, rain_dfs = [], []
temp_dfs_seasonal, rain_dfs_seasonal = [], []

# Load data for all 4 countries
for country in countries:
    file_name = f"{country}.xlsx"
    
    if os.path.exists(os.path.join(script_dir, file_name)):
        file_path = os.path.join(script_dir, file_name)
    elif os.path.exists(os.path.join(terminal_dir, file_name)):
        file_path = os.path.join(terminal_dir, file_name)
    else:
        continue

    print(f"✔️ Found {file_name}! Extracting pages...")
    try:
        # Annual
        df_t = pd.read_excel(file_path, sheet_name='Mean temp', skiprows=2)[['year', 'annual']]
        df_t.rename(columns={'annual': f'{country}_Temp'}, inplace=True)
        df_t.set_index('year', inplace=True)
        temp_dfs.append(df_t)
        
        df_r = pd.read_excel(file_path, sheet_name='Rainfall', skiprows=2)[['year', 'annual']]
        df_r.rename(columns={'annual': f'{country}_Rain'}, inplace=True)
        df_r.set_index('year', inplace=True)
        rain_dfs.append(df_r)

        # Seasonal
        df_ts = pd.read_excel(file_path, sheet_name='Mean temp', skiprows=2)[['year'] + seasons]
        df_ts.set_index('year', inplace=True)
        df_ts.columns = [f"{country}_{s}_Temp" for s in seasons]
        temp_dfs_seasonal.append(df_ts)
        
        df_rs = pd.read_excel(file_path, sheet_name='Rainfall', skiprows=2)[['year'] + seasons]
        df_rs.set_index('year', inplace=True)
        df_rs.columns = [f"{country}_{s}_Rain" for s in seasons]
        rain_dfs_seasonal.append(df_rs)
    except Exception as e:
        print(f"❌ Error reading {file_name}: {e}")

# Process Annual Data
df_temp_all = pd.concat(temp_dfs, axis=1)
df_rain_all = pd.concat(rain_dfs, axis=1)

df_uk = pd.DataFrame()
df_uk['UK_Mean_Temp'] = df_temp_all.mean(axis=1)
df_uk['UK_Mean_Rainfall'] = df_rain_all.mean(axis=1)
df_uk.dropna(inplace=True)

df_uk['Year_Num'] = df_uk.index.astype(int)
df_uk['Decade'] = (df_uk['Year_Num'] // 10) * 10 
df_uk.index = pd.to_datetime(df_uk.index.astype(int).astype(str), format='%Y')
df_uk = df_uk.sort_index()

df_temp_all.index = pd.to_datetime(df_temp_all.index.astype(int).astype(str), format='%Y')
df_rain_all.index = pd.to_datetime(df_rain_all.index.astype(int).astype(str), format='%Y')

# Process Seasonal Data
df_temp_all_s = pd.concat(temp_dfs_seasonal, axis=1)
df_rain_all_s = pd.concat(rain_dfs_seasonal, axis=1)
df_uk_s = pd.DataFrame()

for s in seasons:
    t_cols = [c for c in df_temp_all_s.columns if f"_{s}_Temp" in c]
    r_cols = [c for c in df_rain_all_s.columns if f"_{s}_Rain" in c]
    df_uk_s[f'{s.capitalize()}_Temp'] = df_temp_all_s[t_cols].mean(axis=1)
    df_uk_s[f'{s.capitalize()}_Rain'] = df_rain_all_s[r_cols].mean(axis=1)

df_uk_s.dropna(inplace=True)
df_uk_s['Year_Num'] = df_uk_s.index.astype(int)
df_uk_s['Decade'] = (df_uk_s['Year_Num'] // 10) * 10
df_uk_s.index = pd.to_datetime(df_uk_s.index.astype(int).astype(str), format='%Y')

print(f"\n✅ Data successfully loaded! Total years available: {len(df_uk)}")



# STEP 2: STORYTELLING VISUALIZATIONS (ALL CHARTS)

print("\n--- Generating Storytelling Visualizations (Close each to see the next) ---")
sns.set_theme(style="whitegrid", context="talk")

# 📊 VISUAL 1: The Core Trend (Dual Axis)
fig, ax1 = plt.subplots(figsize=(14, 6))
ax2 = ax1.twinx()
ax1.plot(df_uk.index, df_uk['UK_Mean_Temp'].rolling(10, min_periods=1).mean(), color='crimson', linewidth=3, label='Temperature (10-yr)')
ax2.plot(df_uk.index, df_uk['UK_Mean_Rainfall'].rolling(10, min_periods=1).mean(), color='dodgerblue', linewidth=3, linestyle='--', label='Rainfall (10-yr)')
ax1.set_xlabel('Year', fontweight='bold')
ax1.set_ylabel('Temperature (°C)', color='crimson', fontweight='bold')
ax2.set_ylabel('Rainfall (mm)', color='dodgerblue', fontweight='bold')
plt.title('V1: UK Climate Story - Temperature vs. Rainfall Trends', fontweight='bold', pad=15)
fig.legend(loc="upper left", bbox_to_anchor=(0.1,0.9))
plt.show()

# 📊 VISUAL 2: Bivariate Distribution (JointPlot)
g = sns.jointplot(x='UK_Mean_Temp', y='UK_Mean_Rainfall', data=df_uk, kind='reg', 
                  color='purple', scatter_kws={'alpha':0.6}, line_kws={'color': 'red'})
g.fig.suptitle('V2: Correlation - Are hotter years also wetter?', y=1.02, fontweight='bold')
g.set_axis_labels('Annual Mean Temperature (°C)', 'Annual Total Rainfall (mm)')
plt.show()

# 📊 VISUAL 3: Data Distribution (Histograms)
fig, axes = plt.subplots(1, 2, figsize=(16, 5))
sns.histplot(df_uk['UK_Mean_Temp'], kde=True, ax=axes[0], color='coral', bins=15)
axes[0].set_title('V3a: Distribution of UK Annual Temperatures')
sns.histplot(df_uk['UK_Mean_Rainfall'], kde=True, ax=axes[1], color='skyblue', bins=15)
axes[1].set_title('V3b: Distribution of UK Annual Rainfall')
plt.tight_layout()
plt.show()

# 📊 VISUAL 4: Country Comparison Panel
fig, axes = plt.subplots(1, 2, figsize=(16, 6))
for col in df_temp_all.columns:
    axes[0].plot(df_temp_all.index, df_temp_all[col].rolling(10, min_periods=1).mean(), label=col.replace('_Temp', ''), linewidth=2)
axes[0].set_title('V4a: Regional Warming (Countries Compared)')
axes[0].legend()
for col in df_rain_all.columns:
    axes[1].plot(df_rain_all.index, df_rain_all[col].rolling(10, min_periods=1).mean(), label=col.replace('_Rain', ''), linewidth=2)
axes[1].set_title('V4b: Regional Precipitation (Countries Compared)')
axes[1].legend()
plt.tight_layout()
plt.show()

# 📊 VISUAL 5: Annual Decadal Volatility (Violin Plots)
fig, axes = plt.subplots(2, 1, figsize=(14, 12))
sns.violinplot(x='Decade', y='UK_Mean_Temp', data=df_uk, ax=axes[0], palette='YlOrRd', inner='quartile')
axes[0].set_title('V5a: Temperature Shifts by Decade', fontweight='bold')
sns.violinplot(x='Decade', y='UK_Mean_Rainfall', data=df_uk, ax=axes[1], palette='Blues', inner='quartile')
axes[1].set_title('V5b: Rainfall Volatility by Decade', fontweight='bold')
plt.tight_layout()
plt.show()

# 📊 VISUAL 6: SEASONAL WARMING HEATMAP (The "Stripes")
df_heat = df_uk_s[['Winter_Temp', 'Spring_Temp', 'Summer_Temp', 'Autumn_Temp']].copy()
df_heat.columns = ['Winter', 'Spring', 'Summer', 'Autumn']
df_heat_T = df_heat.T
df_heat_T.columns = df_heat_T.columns.year 

plt.figure(figsize=(16, 4))
sns.heatmap(df_heat_T, cmap='coolwarm', center=df_heat.values.mean(), cbar_kws={'label': 'Temp (°C)'})
plt.title('V6: Seasonal Warming Stripes (Historical Heatmap)', fontweight='bold', pad=15)
plt.yticks(rotation=0)
plt.show()

# 📊 VISUAL 7: DECADAL SEASONAL SHIFT (Pointplot)
df_s_melted_temp = df_uk_s.reset_index().melt(id_vars=['Decade'], value_vars=['Winter_Temp', 'Spring_Temp', 'Summer_Temp', 'Autumn_Temp'], var_name='Season', value_name='Temperature (°C)')
df_s_melted_temp['Season'] = df_s_melted_temp['Season'].str.replace('_Temp', '')

plt.figure(figsize=(14, 6))
sns.pointplot(data=df_s_melted_temp, x='Decade', y='Temperature (°C)', hue='Season', palette={'Winter':'blue', 'Spring':'green', 'Summer':'red', 'Autumn':'orange'}, markers=['o', 's', 'D', '^'])
plt.title('V7: Decadal Shifts in UK Seasonal Temperatures', fontweight='bold', pad=15)
plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
plt.tight_layout()
plt.show()

# 📊 VISUAL 8: SEASONAL RAINFALL VOLATILITY (Violin Plots)
df_s_melted_rain = df_uk_s.reset_index().melt(id_vars=['Decade'], value_vars=['Winter_Rain', 'Spring_Rain', 'Summer_Rain', 'Autumn_Rain'], var_name='Season', value_name='Rainfall (mm)')
df_s_melted_rain['Season'] = df_s_melted_rain['Season'].str.replace('_Rain', '')

plt.figure(figsize=(14, 6))
sns.violinplot(data=df_s_melted_rain, x='Season', y='Rainfall (mm)', hue='Season', palette={'Winter':'darkblue', 'Spring':'lightgreen', 'Summer':'lightcoral', 'Autumn':'gold'}, inner='quartile')
plt.title('V8: Rainfall Volatility by Season', fontweight='bold', pad=15)
plt.show()


# STEP 3: TIME SERIES MODELING (ARIMA)

print("\n--- Starting Modeling & Forecasting ---")

train_size = int(len(df_uk) * 0.8)
train, test = df_uk.iloc[:train_size], df_uk.iloc[train_size:]

X_train_lr = np.arange(len(train)).reshape(-1, 1)
y_train_lr = train['UK_Mean_Temp'].values
X_test_lr = np.arange(len(train), len(df_uk)).reshape(-1, 1)
y_test_lr = test['UK_Mean_Temp'].values

lr_model = LinearRegression()
lr_model.fit(X_train_lr, y_train_lr)
lr_preds = lr_model.predict(X_test_lr)

arima_model = ARIMA(train['UK_Mean_Temp'], order=(1, 1, 1))
arima_result = arima_model.fit()
arima_preds = arima_result.predict(start=len(train), end=len(df_uk)-1, dynamic=False)

forecast_steps = len(test) + 10
forecast_result = arima_result.get_forecast(steps=forecast_steps)
future_mean = forecast_result.predicted_mean
future_ci = forecast_result.conf_int() 

# 📊 VISUAL 9: Master Forecast Chart
plt.figure(figsize=(14, 7))
plt.plot(df_uk.index, df_uk['UK_Mean_Temp'], label='Historical Data', color='black', alpha=0.5, linewidth=1.5)
plt.plot(df_uk.index, df_uk['UK_Mean_Temp'].rolling(10, min_periods=1).mean(), label='Historical Trend (10-yr)', color='darkred', linewidth=2)
plt.plot(test.index, arima_preds, label='ARIMA Test Predictions', color='orange', linestyle='--', linewidth=2.5)

future_dates = pd.date_range(start=test.index[0], periods=forecast_steps, freq='YS')
plt.plot(future_dates, future_mean, label='ARIMA 10-Year Future Forecast', color='red', linewidth=3)
plt.fill_between(future_dates, future_ci.iloc[:, 0], future_ci.iloc[:, 1], color='red', alpha=0.15, label='Forecast Confidence Interval')

plt.title('V9: Predictive Analytics - UK Climate Forecasting (ARIMA Model)', fontweight='bold', pad=15)
plt.ylabel('Temperature (°C)')
plt.xlabel('Year')
plt.legend(loc='upper left')
plt.show()


# STEP 4: MATHEMATICAL EVALUATION OUTPUTS

print("\n=============================================")
print("          RESULTS FOR YOUR REPORT            ")
print("=============================================\n")

def print_metrics(y_true, y_pred, model_name):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)
    print(f"{model_name} -> MAE: {mae:.3f} | RMSE: {rmse:.3f} | R²: {r2:.3f}")

print_metrics(y_test_lr, lr_preds, "Linear Regression")
print_metrics(test['UK_Mean_Temp'], arima_preds, "ARIMA Model")

print(f"\nOverall Annual Warming Rate: {lr_model.coef_[0]:.4f}°C per year")

print("\n--- Deep Dive: Which Season is Warming Fastest? ---")
years_x = np.arange(len(df_uk_s)).reshape(-1, 1)
for s in seasons:
    y = df_uk_s[f'{s.capitalize()}_Temp'].values
    lr_s = LinearRegression()
    lr_s.fit(years_x, y)
    print(f"{s.capitalize()} Warming Rate: {lr_s.coef_[0]:.4f} °C per year")

print("\n--- Rainfall Volatility Check ---")
std_first = df_uk['UK_Mean_Rainfall'].iloc[:len(df_uk)//2].std()
std_second = df_uk['UK_Mean_Rainfall'].iloc[len(df_uk)//2:].std()
print(f"Standard Deviation First Half:  {std_first:.2f} mm")
print(f"Standard Deviation Second Half: {std_second:.2f} mm")
if std_second > std_first:
    print("Conclusion: Rainfall variance is INCREASING (more extreme wet/dry events).")

