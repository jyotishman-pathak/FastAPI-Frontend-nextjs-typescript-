import joblib
m = joblib.load('hybrid_model.pkl')
features = list(m.feature_names_in_)
print("Is feat_10 in features?", 'feat_10' in features)
print("Is feat_0 in features?", 'feat_0' in features)
print("Is feat_518 in features?", 'feat_518' in features)
print("Length of features:", len(features))
