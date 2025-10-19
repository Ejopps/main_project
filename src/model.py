from sklearn.linear_model import LogisticRegression

def train_model(X, y):
    clf = LogisticRegression(max_iter=500)
    clf.fit(X, y)
    return clf
