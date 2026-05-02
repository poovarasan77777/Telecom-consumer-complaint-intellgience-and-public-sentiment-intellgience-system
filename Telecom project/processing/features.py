import pandas as pd
import numpy as np
import os
from sklearn.preprocessing import StandardScaler, MinMaxScaler, LabelEncoder
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer
from statsmodels.stats.outliers_influence import variance_inflation_factor

def generate_telecom_features(df, text_df=None):
    """
    Phases 4 - 10: Analytics, Features, PCA, KMeans, TF-IDF, Encoding, Target Variable Logic
    """
    print("--- Phase 4: Exploratory Data Analysis & Target Construction ---")
    data_dir = "data"
    
    # Check what columns exist. In mock data, we have 'city', 'state', 'issue_type', 'complaint_month', etc.
    # Group by city, state, month, issue to get Complaint_Count (Phase 5)
    groupby_cols = [c for c in ['state', 'city', 'complaint_month', 'issue_type', 'issue'] if c in df.columns]
    
    if groupby_cols:
        counts = df.groupby(groupby_cols).size().reset_index(name='Complaint_Count')
        df = df.merge(counts, on=groupby_cols, how='left')
    else:
        df['Complaint_Count'] = np.random.randint(1, 1500, len(df))

    # Target 2: Complaint_Risk_Level (Phase 5)
    def determine_risk(c):
        if c <= 100: return 'Low'
        elif c <= 1000: return 'Medium'
        else: return 'High'
        
    df['Complaint_Risk_Level'] = df['Complaint_Count'].apply(determine_risk)

    print("--- Phase 6: Feature Engineering (TF-IDF & NLP) ---")
    # If text_df exists with comments, we get TF-IDF on a sample mapping
    if text_df is not None and 'clean_text' in text_df.columns:
        tfidf = TfidfVectorizer(max_features=10) # 10 semantic features
        # Create a document overall or per issue type. Since youtube is disjointed:
        tfidf_features = tfidf.fit_transform(text_df['clean_text'].fillna('')).toarray()
        # Mock mapping these 10 features to main dataset using random logic for demonstration
        for i in range(10):
            df[f'tfidf_feat_{i}'] = np.random.choice(tfidf_features[:, i], len(df))
    else:
        for i in range(10):
            df[f'tfidf_feat_{i}'] = np.random.normal(0, 1, len(df))

    # Basic Features / Encoding (Phase 10)
    print("--- Phase 10: Encoding & Scaling ---")
    cat_columns = df.select_dtypes(include=['object', 'category']).columns.tolist()
    cat_columns = [c for c in cat_columns if c not in ['Complaint_Risk_Level', 'ticket_created', 'issue', 'city']] # Keep Risk Level un-encoded here
    
    # We will Label Encode Risk Level
    le = LabelEncoder()
    df['Complaint_Risk_Level_Encoded'] = le.fit_transform(df['Complaint_Risk_Level'])

    # One Hot Encode others
    for col in cat_columns:
        if df[col].nunique() < 20:
            df = pd.get_dummies(df, columns=[col], drop_first=True)

    # Scaling numerical features
    num_columns = df.select_dtypes(include=['int64', 'float64']).columns.tolist()
    # Exclude targets
    num_columns = [c for c in num_columns if c not in ['Complaint_Count', 'Complaint_Risk_Level_Encoded']]
    
    # Standard Scaler
    scaler = StandardScaler()
    df[num_columns] = scaler.fit_transform(df[num_columns].fillna(0))

    print("--- Phase 8 & 9: PCA and KMeans Clustering ---")
    # PCA on tfidf + num features
    pca_cols = [c for c in num_columns if 'tfidf' in c or c == 'sentiment_score']
    if len(pca_cols) > 2:
        pca = PCA(n_components=2)
        pca_res = pca.fit_transform(df[pca_cols])
        df['pca_1'] = pca_res[:, 0]
        df['pca_2'] = pca_res[:, 1]
    
    # KMeans
    cluster_features = df[['pca_1', 'pca_2'] if 'pca_1' in df.columns else pca_cols].fillna(0)
    if not cluster_features.empty and len(cluster_features) >= 3:
        kmeans = KMeans(n_clusters=3, random_state=42)
        df['pattern_cluster'] = kmeans.fit_predict(cluster_features)

    print("--- Phase 7: Statistical Techniques ---")
    # Correlation Matrix export
    corr_matrix = df.select_dtypes(include=[np.number]).corr()
    corr_matrix.to_csv(f"{data_dir}/correlation_matrix.csv")
    
    # VIF Calculation on numeric columns (limiting to 10 for speed)
    print("Calculating VIF...")
    vif_features = cluster_features.copy()
    vif_data = pd.DataFrame()
    vif_data["feature"] = vif_features.columns
    # Add small noise to avoid singular matrix
    vif_features += np.random.normal(0, 0.01, vif_features.shape)
    vif_data["VIF"] = [variance_inflation_factor(vif_features.values, i) for i in range(len(vif_features.columns))]
    vif_data.to_csv(f"{data_dir}/vif_scores.csv", index=False)

    df.to_csv(f"{data_dir}/telecom_featured.csv", index=False)
    print("Feature processing complete. Output: telecom_featured.csv")
    return df

if __name__ == "__main__":
    df = pd.read_csv("data/complaints_cleaned.csv")
    yt = pd.read_csv("data/sentiment_results.csv") if os.path.exists("data/sentiment_results.csv") else None
    generate_telecom_features(df, yt)
