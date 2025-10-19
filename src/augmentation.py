from imblearn.over_sampling import ADASYN

def apply_adasyn(X, y):
    adasyn = ADASYN(random_state=42)
    X_res, y_res = adasyn.fit_resample(X, y)
    return X_res, y_res
