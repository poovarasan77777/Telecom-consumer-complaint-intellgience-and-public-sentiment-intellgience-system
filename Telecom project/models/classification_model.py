import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

import warnings
warnings.filterwarnings('ignore')

def run_classification_pipeline(X_train, X_test, y_train, y_test):
    """
    Phase 6: Classification Models
    Predicts 'EV_Adoption_Level'. Models: Logistic Regression, Random Forest, SVM.
    """
    print("--- Running Classification Pipeline (Phase 6) ---")
    
    models = {
        'Logistic Regression': LogisticRegression(max_iter=1000),
        'Random Forest': RandomForestClassifier(n_estimators=50, random_state=42),
        'SVM': SVC(kernel='linear')
    }

    results = []
    trained_models = {}
    
    for name, model in models.items():
        # Depending on data size, SVM can be slow. If user provides large EV dataset we might cap it to speed up
        max_samples_for_svm = 5000 if name == 'SVM' and len(X_train) > 5000 else len(X_train)
        
        X_train_sub = X_train[:max_samples_for_svm]
        y_train_sub = y_train[:max_samples_for_svm]
        
        model.fit(X_train_sub, y_train_sub)
        y_pred = model.predict(X_test)
        
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, average='weighted', zero_division=0)
        rec = recall_score(y_test, y_pred, average='weighted', zero_division=0)
        f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)
        
        results.append({
            'Model': name,
            'Accuracy': acc,
            'Precision': prec,
            'Recall': rec,
            'F1-Score': f1
        })
        trained_models[name] = model

    results_df = pd.DataFrame(results)
    results_df.to_csv("data/classification_results.csv", index=False)
    
    best_model_name = results_df.loc[results_df['F1-Score'].idxmax()]['Model']
    print("Classification Models Evaluated. Results saved to data/classification_results.csv")
    print(f"Best Classification Model: {best_model_name}")
    
    return results_df, trained_models[best_model_name]
