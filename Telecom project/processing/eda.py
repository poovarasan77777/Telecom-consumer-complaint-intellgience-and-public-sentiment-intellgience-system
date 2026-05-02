import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
import seaborn as sns

def perform_eda(df, output_dir="data/eda_outputs"):
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    print("--- Exploratory Data Analysis (EDA) ---")
    
    # 1. Dataset overview
    print(f"Shape: {df.shape}")
    print("Columns:", df.columns.tolist())
    
    with open(f"{output_dir}/dataset_overview.txt", "w", encoding="utf-8") as f:
        f.write(f"Shape: {df.shape}\n")
        f.write(f"Columns: {df.columns.tolist()}\n")
        f.write("\nDataTypes:\n")
        f.write(df.dtypes.to_string())
    
    # 2. Missing value analysis
    missing_vals = df.isnull().sum()
    missing_vals.to_csv(f"{output_dir}/missing_values.csv")
    print("Missing Values Saved.")

    # 3. Summary statistics
    summary_stats = df.describe()
    summary_stats.to_csv(f"{output_dir}/summary_stats.csv")
    print("Summary Stats Saved.")

    # 4. Visualizations
    # We will generate static plots for completeness, though Streamlit will have interactive ones
    sns.set_theme(style="whitegrid")

    # EV type distribution
    if "Electric Vehicle Type" in df.columns:
        plt.figure(figsize=(10, 6))
        sns.countplot(y="Electric Vehicle Type", data=df, palette="muted", order=df["Electric Vehicle Type"].value_counts().index)
        plt.title("EV Type Distribution")
        plt.tight_layout()
        plt.savefig(f"{output_dir}/ev_type_distribution.png")
        plt.close()

    # Electric range distribution
    if "Electric Range" in df.columns:
        plt.figure(figsize=(10, 6))
        sns.histplot(df["Electric Range"], bins=50, kde=True, color="blue")
        plt.title("Electric Range Distribution")
        plt.xlabel("Range (miles)")
        plt.tight_layout()
        plt.savefig(f"{output_dir}/electric_range_distribution.png")
        plt.close()

    # EV adoption by city
    if "City" in df.columns:
        top_cities = df['City'].value_counts().head(20)
        plt.figure(figsize=(12, 8))
        sns.barplot(x=top_cities.values, y=top_cities.index, palette="viridis")
        plt.title("Top 20 Cities by EV Adoption")
        plt.xlabel("Count")
        plt.ylabel("City")
        plt.tight_layout()
        plt.savefig(f"{output_dir}/adoption_by_city.png")
        plt.close()

    # Correlation heatmap (numerical features only)
    numerical_df = df.select_dtypes(include=[np.number])
    if not numerical_df.empty:
        plt.figure(figsize=(10, 8))
        corr = numerical_df.corr()
        sns.heatmap(corr, annot=True, cmap="coolwarm", fmt=".2f")
        plt.title("Correlation Heatmap")
        plt.tight_layout()
        plt.savefig(f"{output_dir}/correlation_heatmap.png")
        plt.close()

    print("EDA Visualizations Saved to", output_dir)
    print("---------------------------------------")
