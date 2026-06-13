import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import os

# Create a directory for outputs
output_dir = 'analysis_outputs'
if not os.path.exists(output_dir):
    os.makedirs(output_dir)

def log(text):
    with open(os.path.join(output_dir, 'analysis_log.txt'), 'a') as f:
        f.write(text + '\n')
    print(text)

# 1. Import the dataset
url = "covid-data.csv"
df = pd.read_csv(url)
log("--- Part 1: High Level Data Understanding ---")

# 2. High Level Data Understanding
log(f"a. No. of rows: {df.shape[0]}, columns: {df.shape[1]}")
log("b. Data types of columns:")
log(str(df.dtypes))
log("c. Info & describe:")
log(str(df.describe()))

# 3. Low Level Data Understanding
log("\n--- Part 1: Low Level Data Understanding ---")
log(f"a. Count of unique values in location column: {df['location'].nunique()}")
log("b. Continent with maximum frequency:")
log(str(df['continent'].value_counts().idxmax()))
log(f"c. Maximum value in 'total_cases': {df['total_cases'].max()}")
log(f"   Mean value in 'total_cases': {df['total_cases'].mean()}")
log(f"d. 25%, 50% & 75% quartile value in 'total_deaths':\n{df['total_deaths'].quantile([0.25, 0.5, 0.75])}")
log(f"e. Continent with maximum 'human_development_index': {df.groupby('continent')['human_development_index'].max().idxmax()}")
log(f"f. Continent with minimum 'gdp_per_capita': {df.groupby('continent')['gdp_per_capita'].min().idxmin()}")

# 4. Filter the dataframe
columns_to_keep = ['continent', 'location', 'date', 'total_cases', 'total_deaths', 'gdp_per_capita', 'human_development_index']
df = df[columns_to_keep]
log("\n--- Part 1: Data Filtering ---")
log("Dataframe filtered and updated.")

# 5. Data Cleaning
log("\n--- Part 1: Data Cleaning ---")
# a. Remove all duplicates
initial_rows = df.shape[0]
df = df.drop_duplicates()
log(f"a. Duplicates removed. Rows before: {initial_rows}, after: {df.shape[0]}")

# b. Find missing values in all columns
log("b. Missing values in all columns:")
log(str(df.isnull().sum()))

# c. Remove all observations where continent column value is missing
df = df.dropna(subset=['continent'])
log(f"c. Rows after removing missing continent: {df.shape[0]}")

# d. Fill all missing values with 0
df = df.fillna(0)
log("d. All remaining missing values filled with 0.")

# 6. Date time format
log("\n--- Part 1: Date Time Format ---")
# a. Convert date column to datetime
df['date'] = pd.to_datetime(df['date'])
# b. Create new column month
df['month'] = df['date'].dt.month
log("Date converted and month column created.")

# 7. Data Aggregation
log("\n--- Part 1: Data Aggregation ---")
# a. Find max value in all columns using groupby on 'continent'
df_groupby = df.groupby('continent').max().reset_index()
log("a. Grouped by continent and found max values.")
# b. Store the result in df_groupby
# (Already done in previous step)
log("b. df_groupby created.")

# 8. Feature Engineering
log("\n--- Part 1: Feature Engineering ---")
# a. Create new feature 'total_deaths_to_total_cases'
df_groupby['total_deaths_to_total_cases'] = df_groupby['total_deaths'] / df_groupby['total_cases']
log("a. Feature 'total_deaths_to_total_cases' created.")

# 9. Data Visualization
log("\n--- Part 1: Data Visualization ---")
# a. Univariate analysis on 'gdp_per_capita'
plt.figure(figsize=(10, 6))
sns.histplot(df_groupby['gdp_per_capita'], kde=True)
plt.title('Univariate analysis on gdp_per_capita')
plt.savefig(os.path.join(output_dir, '9a_gdp_per_capita_dist.png'))
plt.close()

# b. Scatter plot of 'total_cases' & 'gdp_per_capita'
plt.figure(figsize=(10, 6))
sns.scatterplot(data=df_groupby, x='gdp_per_capita', y='total_cases', hue='continent')
plt.title('Scatter plot of total_cases vs gdp_per_capita')
plt.savefig(os.path.join(output_dir, '9b_total_cases_vs_gdp.png'))
plt.close()

# c. Pairplot on df_groupby dataset
# Note: Pairplot can be slow and cluttered with many columns. Selecting numeric columns.
pairplot_fig = sns.pairplot(df_groupby)
pairplot_fig.savefig(os.path.join(output_dir, '9c_pairplot.png'))
plt.close()

# d. Bar plot of 'continent' column with 'total_cases'
plt.figure(figsize=(10, 6))
sns.catplot(data=df_groupby, x='continent', y='total_cases', kind='bar')
plt.title('Total Cases by Continent')
plt.savefig(os.path.join(output_dir, '9d_total_cases_by_continent.png'))
plt.close()

log("Visualizations saved.")

# 10. Save the df_groupby dataframe
df_groupby.to_csv(os.path.join(output_dir, 'df_groupby.csv'), index=False)
log("df_groupby saved to csv.")
