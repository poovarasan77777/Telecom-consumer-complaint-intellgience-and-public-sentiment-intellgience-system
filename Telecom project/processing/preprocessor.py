import pandas as pd
from sklearn.preprocessing import StandardScaler, MinMaxScaler, LabelEncoder
from sklearn.model_selection import train_test_split

def preprocess_data(df, target_col, task_type="regression"):
    """
    Phase 3: Data Preprocessing
    Scales features, encodes categoricals, and splits data.
    """
    print(f"--- Preprocessing Data for {task_type} ---")
    
    # Drop columns that are ids or not useful for modeling
    drop_cols = ['VIN (1-10)', 'DOL Vehicle ID', 'Vehicle Location']
    df_model = df.drop(columns=[col for col in drop_cols if col in df.columns])
    
    # Handle categoricals
    categorical_cols = df_model.select_dtypes(include=['object', 'category']).columns.tolist()
    if target_col in categorical_cols:
        categorical_cols.remove(target_col)
        
    # Label Encoding for Target if Classification
    if task_type == "classification" and df_model[target_col].dtype == 'object':
        le = LabelEncoder()
        df_model[target_col] = le.fit_transform(df_model[target_col])
        
    # One-Hot Encoding for categorical features
    if categorical_cols:
        # Limit one-hot encoding dimensions by taking top N categories for high cardinality fields
        for col in categorical_cols:
            if df_model[col].nunique() > 20: # High cardinality handling
                top_20 = df_model[col].value_counts().nlargest(20).index
                df_model[col] = df_model[col].where(df_model[col].isin(top_20), 'Other')
        df_model = pd.get_dummies(df_model, columns=categorical_cols, drop_first=True)
    
    # Fill remaining NaNs
    df_model = df_model.fillna(df_model.median(numeric_only=True))
    
    # Features and Target
    X = df_model.drop(columns=[target_col])
    y = df_model[target_col]
    
    # Train Test Split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Scaling
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Convert back to DataFrame to preserve names
    X_train_scaled = pd.DataFrame(X_train_scaled, columns=X.columns)
    X_test_scaled = pd.DataFrame(X_test_scaled, columns=X.columns)
    
    print("Preprocessing Complete.")
    return X_train_scaled, X_test_scaled, y_train, y_test
