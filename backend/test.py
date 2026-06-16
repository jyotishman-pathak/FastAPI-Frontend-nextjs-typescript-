import numpy as np
import pandas as pd
import joblib

final_model = joblib.load('hybrid_model.pkl')
feats = np.zeros(519).tolist()
cols = ['nuclei_count','mean_area','mean_eccentricity','mean_solidity','mean_intensity','texture_contrast','texture_energy']
df = pd.DataFrame([feats], columns=[f"feat_{i}" for i in range(519)])
for i, c in enumerate(cols): df.rename(columns={f"feat_{i}": c}, inplace=True)

print("DF columns:", list(df.columns)[:15])
print("Model features:", list(final_model.feature_names_in_)[:15])

try:
    final_model.predict_proba(df)
    print("SUCCESS")
except Exception as e:
    print("ERROR:", e)
