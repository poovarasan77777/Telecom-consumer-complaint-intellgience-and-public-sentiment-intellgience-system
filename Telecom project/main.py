import os
import pandas as pd

from processing.ingestion import run_ingestion_and_cleaning
from processing.features import generate_telecom_features
from models.regression_models import run_regression_pipeline
from models.classification_models import run_classification_pipeline
from models.nlp_models import run_nlp_pipeline

import warnings
warnings.filterwarnings('ignore')

def main():
    print("=====================================================")
    print("  Telecom Intelligence & Sentiment Analysis System")
    print("=====================================================\n")
    
    # Phase 1-3
    fcc_df, yt_df = run_ingestion_and_cleaning()
    
    # Phase 4-10
    telecom_df = generate_telecom_features(fcc_df, yt_df)
    
    # Phase 11 & 12
    reg_res = run_regression_pipeline(telecom_df, test_mode=True)
    clf_res = run_classification_pipeline(telecom_df, test_mode=True)
    
    # Phase 13
    nlp_res = run_nlp_pipeline(yt_df)
    
    # Phase 14: Final Model Comparison (MASTER MATRIX)
    print("\n--- Phase 14: Final Model Comparison Matrix ---")
    master_matrix = []
    
    # Extract Regression Best
    for _, row in reg_res.iterrows():
        master_matrix.append({
            'Model': f"[Reg] {row['Model']}",
            'Type': 'Regression',
            'Accuracy %': row['R2 %'], # Proxied accurately
            'Rank': row['Rank']
        })
        
    # Extract Classification Best
    for _, row in clf_res.iterrows():
        master_matrix.append({
            'Model': f"[Clf] {row['Model']}",
            'Type': 'Classification',
            'Accuracy %': row['Accuracy %'],
            'Rank': row['Rank']
        })
        
    # Extract NLP Best
    if 'NLP Model' in nlp_res.columns:
        nlp_res['Rank'] = nlp_res['F1'].rank(ascending=False, method='min')
        for _, row in nlp_res.iterrows():
            master_matrix.append({
                'Model': f"[NLP] {row['NLP Model']}",
                'Type': 'Text Classification',
                'Accuracy %': row['Accuracy'] * 100,
                'Rank': row['Rank']
            })
            
    master_df = pd.DataFrame(master_matrix).sort_values(by='Accuracy %', ascending=False)
    
    # Clean global ranking recalculation
    master_df['Rank'] = master_df['Accuracy %'].rank(ascending=False, method='min')
    master_df.to_csv("data/final_model_ranking.csv", index=False)
    print("MASTER Matrix saved to data/final_model_ranking.csv")
    
    # Phase 15: Best Model Selection
    print("\n--- Phase 15: Best Model Selection ---")
    best_reg = reg_res.loc[reg_res['R2 %'].idxmax()]['Model']
    best_clf = clf_res.loc[clf_res['Accuracy %'].idxmax()]['Model']
    
    if not nlp_res.empty:
        best_nlp = nlp_res.loc[nlp_res['F1'].idxmax()]['NLP Model']
    else:
        best_nlp = "N/A"
        
    overall_best = master_df.iloc[0]['Model']
    
    print(f"Best Regression Model:   {best_reg}")
    print(f"Best Classification Model: {best_clf}")
    print(f"Best NLP Model:            {best_nlp}")
    print(f"OVERALL BEST MODEL:        {overall_best}")
    print("\n[✔] End-to-End Orchestration Complete!")
    
if __name__ == "__main__":
    main()
