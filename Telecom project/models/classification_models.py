import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, AdaBoostClassifier, ExtraTreesClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, log_loss

import warnings
warnings.filterwarnings('ignore')

def run_classification_pipeline(df, test_mode=True):
    """
    Phase 12: Classification Models (ALL supported algorithms)
    Target: Complaint_Risk_Level_Encoded
    Output: Model | Accuracy % | Precision | Recall | F1 | ROC AUC | Rank
    """
    print("--- Phase 12: Classification Modeling (12 Algorithms) ---")
    data_dir = "data"
    
    if test_mode and len(df) > 1000:
        df = df.sample(1000, random_state=42).copy()
        
    X = df.select_dtypes(include=[np.number]).drop(columns=['Complaint_Risk_Level_Encoded', 'Complaint_Count'], errors='ignore').fillna(0)
    y = df['Complaint_Risk_Level_Encoded']
    
    # Ensure y has >1 class
    if len(y.unique()) < 2:
        print("Warning: Only 1 class present in Target. Appending dummy sample.")
        mock_row = X.iloc[-1].copy()
        X = pd.concat([X, pd.DataFrame([mock_row])], ignore_index=True)
        # Assuming original is 0, add 1 etc
        y = pd.concat([y, pd.Series([1 if y.iloc[-1] == 0 else 0])], ignore_index=True)

    stratify_col = y if y.value_counts().min() > 1 else None
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=stratify_col)
    num_classes = len(y.unique())
    is_binary = num_classes == 2

    # Map models
    models = {
        'Logistic Regression': LogisticRegression(max_iter=1000),
        'Decision Tree': DecisionTreeClassifier(max_depth=5),
        'Random Forest': RandomForestClassifier(n_estimators=50, random_state=42),
        'Gradient Boosting': GradientBoostingClassifier(n_estimators=50, random_state=42),
        'XGBoost': XGBClassifier(n_estimators=50, eval_metric='logloss', random_state=42),
        'LightGBM': LGBMClassifier(n_estimators=50, verbose=-1, random_state=42),
        'CatBoost': CatBoostClassifier(iterations=50, verbose=0, random_state=42),
        'KNN': KNeighborsClassifier(n_neighbors=5),
        'SVM': SVC(probability=True, random_state=42),
        'Naive Bayes': GaussianNB(),
        'AdaBoost': AdaBoostClassifier(n_estimators=50, random_state=42),
        'Extra Trees': ExtraTreesClassifier(n_estimators=50, random_state=42)
    }

    results = []
    
    for name, model in models.items():
        try:
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
            
            # For ROC AUC, we need probabilities
            if hasattr(model, "predict_proba"):
                y_prob = model.predict_proba(X_test)
            else:
                y_prob = None
                
            acc = accuracy_score(y_test, y_pred)
            prec = precision_score(y_test, y_pred, average='weighted', zero_division=0)
            rec = recall_score(y_test, y_pred, average='weighted', zero_division=0)
            f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)
            
            # Compute ROC AUC and Log Loss Safely
            roc_auc = "N/A"
            if y_prob is not None:
                if is_binary:
                    roc_auc = roc_auc_score(y_test, y_prob[:, 1])
                else:
                    roc_auc = roc_auc_score(y_test, y_prob, multi_class='ovr')
            
            results.append({
                'Model': name,
                'Accuracy %': acc * 100,
                'Precision': prec,
                'Recall': rec,
                'F1': f1,
                'ROC AUC': roc_auc
            })
        except Exception as e:
            print(f"Skipping {name} due to shape/target compatibility: {e}")

    results_df = pd.DataFrame(results)
    if 'Accuracy %' in results_df.columns:
        results_df['Rank'] = results_df['Accuracy %'].rank(ascending=False, method='min')
        results_df = results_df.sort_values('Rank')
        
    results_df.to_csv(f"{data_dir}/classification_results.csv", index=False)
    print("Classification Evaluation Complete.")
    return results_df

if __name__ == "__main__":
    try:
        data = pd.read_csv("data/telecom_featured.csv")
        run_classification_pipeline(data)
    except Exception as e:
        print("Classification failed:", e)
