"""The SVM fit. joblib runs it in worker processes, which import this module, so it imports nothing else."""


def fit_svm(X, y, C, gamma):
    from sklearn.svm import SVC
    return SVC(C=C, gamma=gamma, kernel="rbf", decision_function_shape="ovr").fit(X, y)
