import pandas as pd
df = pd.read_csv('reports/shap_importance/shap_feature_importance.csv')
g = df.groupby(['feature'])['mean_abs_shap'].mean().reset_index().sort_values('mean_abs_shap', ascending=False)
print('=== Global Feature Ranking (mean |SHAP| across all classes) ===')
for _, r in g.iterrows():
    feat = str(r['feature'])
    val  = float(r['mean_abs_shap'])
    print(f'  {feat:<30s}  {val:.5f}')

