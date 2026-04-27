from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier


def create_logistic_pipeline():
    pipeline = Pipeline(
        [("scaler", StandardScaler()), ("model", LogisticRegression(max_iter=10000))]
    )
    return pipeline


def create_tree_pipeline():
    pipeline = Pipeline(
        [("scaler", StandardScaler()), ("model", DecisionTreeClassifier())]
    )
    return pipeline
