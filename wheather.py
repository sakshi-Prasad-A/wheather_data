# ==========================================
# MULTI-CITY WEATHER ANALYTICS DASHBOARD
# ==========================================

import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

sns.set_theme(style="whitegrid", palette="coolwarm")

# ------------------------------------------
# LOAD DATA
# ------------------------------------------

df = pd.read_csv("weather_dataset_2025.csv")

print("First 5 Rows:")
print(df.head())

# ------------------------------------------
# DATA CLEANING
# ------------------------------------------

print("\nMissing Values:")
print(df.isnull().sum())

# FIX COLUMN NAME (IMPORTANT)
df['Date'] = pd.to_datetime(df['Date'])

# Sort for trend analysis
df = df.sort_values('Date')

# No heavy missing values expected, but safe handling
df['Precipitation_mm'] = df['Precipitation_mm'].fillna(0)
df['Wind_Speed_km_h'] = df['Wind_Speed_km_h'].fillna(df['Wind_Speed_km_h'].median())

# ------------------------------------------
# FEATURE ENGINEERING
# ------------------------------------------

df['Year'] = df['Date'].dt.year
df['Month'] = df['Date'].dt.month
df['Day'] = df['Date'].dt.day

df['Temp_Category'] = pd.cut(
    df['Temperature_C'],
    bins=[-10, 10, 20, 30, 40, 60],
    labels=['Very Cold', 'Cold', 'Moderate', 'Warm', 'Hot']
)

# ------------------------------------------
# KPI DASHBOARD (EXECUTIVE SUMMARY)
# ------------------------------------------

avg_temp = df['Temperature_C'].mean()
max_temp = df['Temperature_C'].max()
min_temp = df['Temperature_C'].min()
avg_humidity = df['Humidity_%'].mean()
total_rain = df['Precipitation_mm'].sum()

print("\n===== WEATHER KPI DASHBOARD =====")
print(f"Average Temperature: {avg_temp:.2f}°C")
print(f"Max Temperature: {max_temp:.2f}°C")
print(f"Min Temperature: {min_temp:.2f}°C")
print(f"Average Humidity: {avg_humidity:.2f}%")
print(f"Total Precipitation: {total_rain:.2f} mm")

# ==========================================
# DASHBOARD 1 - TEMPERATURE TRENDS
# ==========================================

plt.figure(figsize=(14,5))
sns.lineplot(data=df, x='Date', y='Temperature_C', hue='City')
plt.title("Temperature Trend Across Cities")
plt.xticks(rotation=45)
plt.show()

# Average temperature by city
city_temp = df.groupby('City')['Temperature_C'].mean().sort_values()

plt.figure(figsize=(12,5))
sns.barplot(x=city_temp.index, y=city_temp.values)
plt.title("Average Temperature by City")
plt.xticks(rotation=45)
plt.show()

# ==========================================
# DASHBOARD 2 - WEATHER DISTRIBUTION
# ==========================================

fig, axes = plt.subplots(2, 2, figsize=(15,10))

sns.histplot(df['Temperature_C'], kde=True, ax=axes[0,0])
axes[0,0].set_title("Temperature Distribution")

sns.histplot(df['Humidity_%'], kde=True, ax=axes[0,1])
axes[0,1].set_title("Humidity Distribution")

sns.boxplot(data=df, x='City', y='Temperature_C', ax=axes[1,0])
axes[1,0].set_title("Temperature by City")
axes[1,0].tick_params(axis='x', rotation=45)

sns.countplot(data=df, x='Condition', ax=axes[1,1])
axes[1,1].set_title("Weather Conditions Frequency")
axes[1,1].tick_params(axis='x', rotation=45)

plt.tight_layout()
plt.show()

# ==========================================
# DASHBOARD 3 - RELATIONSHIPS & INSIGHTS
# ==========================================

fig, axes = plt.subplots(2, 2, figsize=(15,10))

sns.scatterplot(data=df, x='Temperature_C', y='Humidity_%', hue='City', ax=axes[0,0])
axes[0,0].set_title("Temperature vs Humidity")

sns.scatterplot(data=df, x='Temperature_C', y='Wind_Speed_km_h', hue='City', ax=axes[0,1])
axes[0,1].set_title("Temperature vs Wind Speed")

sns.scatterplot(data=df, x='Humidity_%', y='Precipitation_mm', hue='City', ax=axes[1,0])
axes[1,0].set_title("Humidity vs Rainfall")

corr = df[['Temperature_C','Humidity_%','Wind_Speed_km_h','Precipitation_mm']].corr()
sns.heatmap(corr, annot=True, cmap='coolwarm', ax=axes[1,1])
axes[1,1].set_title("Correlation Heatmap")

plt.tight_layout()
plt.show()

# ==========================================
# BONUS DASHBOARD - CITY COMPARISON
# ==========================================

plt.figure(figsize=(12,6))
sns.barplot(data=df, x='City', y='Temperature_C', estimator=np.mean)
plt.title("City-wise Average Temperature Comparison")
plt.xticks(rotation=45)
plt.show()

print("\nWeather Dashboard Generated Successfully!")