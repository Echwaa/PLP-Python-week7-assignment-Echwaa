# Analyzing Data with Pandas and Visualizing Results with Matplotlib

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris

def load_and_prepare_iris():
    """Load Iris dataset and convert to Pandas DataFrame with target names."""
    iris = load_iris()
    df = pd.DataFrame(iris.data, columns=iris.feature_names)
    df['species'] = pd.Categorical.from_codes(iris.target, iris.target_names)
    return df

def explore_data(df):
    """Explore dataset structure and missing values."""
    print("First 5 rows of dataset:")
    print(df.head(), "\n")

    print("Data types and non-null counts:")
    print(df.info(), "\n")

    print("Missing values count per column:")
    print(df.isnull().sum(), "\n")

    # No missing values in Iris dataset but code here for demonstration
    if df.isnull().sum().any():
        print("Handling missing values by filling with column means")
        df.fillna(df.mean(), inplace=True)
    else:
        print("No missing values found.\n")

def basic_analysis(df):
    """Perform basic statistics and group analysis by species."""
    print("Basic descriptive statistics:")
    print(df.describe(), "\n")

    print("Mean sepal length grouped by species:")
    grouped_means = df.groupby('species')['sepal length (cm)'].mean()
    print(grouped_means, "\n")

    # Observation example
    print("Observation: Setosa tends to have shorter sepals on average than Versicolor or Virginica.\n")

def create_visualizations(df):
    """Create required visualizations with customization."""

    sns.set(style="whitegrid")  # seaborn plot style

    # 1. Line Chart: Show sepal length trend per sample index (dummy time series)
    plt.figure(figsize=(10, 6))
    plt.plot(df.index, df['sepal length (cm)'], label='Sepal Length')
    plt.title('Line Chart: Sepal Length Trend Across Samples')
    plt.xlabel('Sample Index')
    plt.ylabel('Sepal Length (cm)')
    plt.legend()
    plt.show()

    # 2. Bar Chart: Mean petal length by species
    plt.figure(figsize=(8, 5))
    sns.barplot(x='species', y='petal length (cm)', data=df, ci=None)
    plt.title('Bar Chart: Average Petal Length by Species')
    plt.xlabel('Species')
    plt.ylabel('Average Petal')
