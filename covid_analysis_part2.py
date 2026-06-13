import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import os

# Create a directory for outputs
output_dir = 'analysis_outputs_part2'
if not os.path.exists(output_dir):
    os.makedirs(output_dir)

def log(text):
    with open(os.path.join(output_dir, 'part2_log.txt'), 'a') as f:
        f.write(text + '\n')
    print(text)

# Load the cleaned data from Part 1 (re-running the basic cleaning steps)
url = "covid-data.csv"
df = pd.read_csv(url)
columns_to_keep = ['continent', 'location', 'date', 'total_cases', 'total_deaths', 'gdp_per_capita', 'human_development_index']
df = df[columns_to_keep]
df = df.dropna(subset=['continent'])
df = df.fillna(0)
df['date'] = pd.to_datetime(df['date'])
df['month'] = df['date'].dt.month

log("--- Part 2: Advanced Analysis and Insights ---")

# 1. Trend Analysis: Monthly Total Cases and Deaths Globally
monthly_trend = df.groupby('month')[['total_cases', 'total_deaths']].sum().reset_index()
plt.figure(figsize=(12, 6))
sns.lineplot(data=monthly_trend, x='month', y='total_cases', marker='o', label='Total Cases')
plt.title('Global Monthly Trend of Total COVID-19 Cases')
plt.xticks(range(1, 13))
plt.ylabel('Total Cases')
plt.savefig(os.path.join(output_dir, 'trend_cases.png'))
plt.close()

# 2. Correlation Analysis
# Analyzing the relationship between socio-economic factors and COVID outcomes
correlation_matrix = df[['total_cases', 'total_deaths', 'gdp_per_capita', 'human_development_index']].corr()
plt.figure(figsize=(10, 8))
sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', fmt=".2f")
plt.title('Correlation Matrix: Socio-Economic Factors vs COVID-19 Outcomes')
plt.savefig(os.path.join(output_dir, 'correlation_matrix.png'))
plt.close()

log("Correlation between Human Development Index and Total Cases: " + str(correlation_matrix.loc['human_development_index', 'total_cases']))
log("Correlation between GDP per Capita and Total Cases: " + str(correlation_matrix.loc['gdp_per_capita', 'total_cases']))

# 3. Top 10 Countries by Total Cases
top_10_countries = df.groupby('location')['total_cases'].max().sort_values(ascending=False).head(10).reset_index()
plt.figure(figsize=(12, 6))
sns.barplot(data=top_10_countries, x='total_cases', y='location', palette='viridis')
plt.title('Top 10 Countries by Total COVID-19 Cases')
plt.savefig(os.path.join(output_dir, 'top_10_countries.png'))
plt.close()

# 4. Mortality Rate Analysis by Continent
continent_stats = df.groupby('continent')[['total_cases', 'total_deaths']].max().reset_index()
continent_stats['mortality_rate'] = (continent_stats['total_deaths'] / continent_stats['total_cases']) * 100
plt.figure(figsize=(10, 6))
sns.barplot(data=continent_stats, x='continent', y='mortality_rate', palette='magma')
plt.title('COVID-19 Mortality Rate by Continent (%)')
plt.ylabel('Mortality Rate (%)')
plt.savefig(os.path.join(output_dir, 'mortality_rate_continent.png'))
plt.close()

log("Mortality Rates by Continent:")
log(str(continent_stats[['continent', 'mortality_rate']]))

log("Part 2 Analysis completed and visualizations saved.")
