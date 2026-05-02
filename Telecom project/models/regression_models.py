import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, KFold, cross_val_score
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, AdaBoostRegressor
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
from catboost import CatBoostRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.svm import SVR
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

import warnings
warnings.filterwarnings('ignore')

def mape(y_true, y_pred):
    y_true, y_pred = np.array(y_true), np.array(y_pred)
    return np.mean(np.abs((y_true - y_pred) / np.maximum(np.abs(y_true), 1))) * 100

def run_regression_pipeline(df, test_mode=True):
    """
    Phase 11: Regression Models (ALL supported algorithms)
    Target: Complaint_Count
    Output Matrix: Model | CV Score | Train Score | Test Score | R2 % | RMSE | Rank
    """
    print("--- Phase 11: Regression Modeling (13 Algorithms) ---")
    data_dir = "data"
    
    # Sub-sampling for performance if test_mode
    if test_mode and len(df) > 1000:
        df = df.sample(1000, random_state=42).copy()
        
    X = df.select_dtypes(include=[np.number]).drop(columns=['Complaint_Count']).fillna(0)
    y = df['Complaint_Count']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    models = {
        'Linear Regression': LinearRegression(),
        'Ridge': Ridge(),
        'Lasso': Lasso(),
        'ElasticNet': ElasticNet(),
        'Decision Tree': DecisionTreeRegressor(max_depth=5),
        'Random Forest': RandomForestRegressor(n_estimators=50, random_state=42),
        'Gradient Boosting': GradientBoostingRegressor(n_estimators=50, random_state=42),
        'XGBoost': XGBRegressor(n_estimators=50, random_state=42),
        'LightGBM': LGBMRegressor(n_estimators=50, random_state=42, verbose=-1),
        'CatBoost': CatBoostRegressor(iterations=50, verbose=0, random_state=42),
        'KNN': KNeighborsRegressor(n_neighbors=5),
        'SVR': SVR(),
        'AdaBoost': AdaBoostRegressor(n_estimators=50, random_state=42)
    }

    results = []
    
    kf = KFold(n_splits=3, shuffle=True, random_state=42)

    for name, model in models.items():
        # CV Score
        cv_scores = cross_val_score(model, X_train, y_train, cv=kf, scoring='r2')
        cv_score = np.mean(cv_scores)
        
        # Fit
        model.fit(X_train, y_train)
        
        # Train Score
        train_pred = model.predict(X_train)
        train_score = r2_score(y_train, train_pred)
        
        # Test Score
        test_pred = model.predict(X_test)
        test_score = r2_score(y_test, test_pred)
        
        # Metrics
        rmse = np.sqrt(mean_squared_error(y_test, test_pred))
        mae = mean_absolute_error(y_test, test_pred)
        mape_val = mape(y_test, test_pred)

        results.append({
            'Model': name,
            'CV Score': cv_score,
            'Train Score': train_score,
            'Test Score': test_score,
            'R2 %': test_score * 100,
            'RMSE': rmse,
            'MAE': mae,
            'MAPE': mape_val
        })
        
    results_df = pd.DataFrame(results)
    # Add Rank
    results_df['Rank'] = results_df['Test Score'].rank(ascending=False, method='min')
    results_df = results_df.sort_values('Rank')
    
    results_df.to_csv(f"{data_dir}/regression_results.csv", index=False)
    print("Regression Evaluation Complete. Included 13 algorithms.")
    return results_df

if __name__ == "__main__":
    try:
        data = pd.read_csv("data/telecom_featured.csv")
        run_regression_pipeline(data)
    except Exception as e:
        print("Error running regression pipeline:", e)
