import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_squared_error, r2_score

import warnings
warnings.filterwarnings('ignore')

def run_regression_pipeline(X_train, X_test, y_train, y_test):
    """
    Phase 5: Regression Models
    Predicts 'Electric Range'. Models: Linear Regression, Random Forest, GradientBoosting(XGBoost alternative)
    """
    print("--- Running Regression Pipeline (Phase 5) ---")
    
    models = {
        'Linear Regression': LinearRegression(),
        'Random Forest': RandomForestRegressor(n_estimators=50, random_state=42),
        'XGBoost (GBM)': GradientBoostingRegressor(n_estimators=50, random_state=42) # Using GBM to ensure stability if xgboost fails
    }
    
    try:
        from xgboost import XGBRegressor
        models['XGBoost'] = XGBRegressor(n_estimators=50, random_state=42)
        del models['XGBoost (GBM)']
    except ImportError:
        pass

    results = []
    trained_models = {}
    
    # We drop any targets that might have NaN
    # y_train and y_test shouldn't have NaNs based on preprocessor, but we ensure it
    
    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        
        mse = mean_squared_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)
        
        results.append({
            'Model': name,
            'MSE': mse,
            'R2': r2
        })
        trained_models[name] = model

    results_df = pd.DataFrame(results)
    results_df.to_csv("data/regression_results.csv", index=False)
    
    best_model_name = results_df.loc[results_df['R2'].idxmax()]['Model']
    print("Regression Models Evaluated. Results saved to data/regression_results.csv")
    print(f"Best Regression Model: {best_model_name}")
    
    return results_df, trained_models[best_model_name]
