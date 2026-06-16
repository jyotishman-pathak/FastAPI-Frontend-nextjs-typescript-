import numpy as np
import joblib
m = joblib.load('hybrid_model.pkl')
feats = np.zeros(519).tolist()
pred = m.predict(np.array([feats]))
print("PREDICT OUTPUT TYPE:", type(pred[0]))
print("PREDICT OUTPUT:", pred[0])
prob = m.predict_proba(np.array([feats]))[0]
print("PROBABILITY:", prob)
