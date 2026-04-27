from preprocessing import load_data, split_data
from pipeline_model import create_logistic_pipeline, create_tree_pipeline
from sklearn.metrics import classification_report

df = load_data("data/breast_cancer.csv")

X_train, X_test, y_train, y_test = split_data(df)

# Logistic Pipeline
print("\n===== Logistic Pipeline =====\n")
log_pipe = create_logistic_pipeline()
log_pipe.fit(X_train, y_train)
log_pred = log_pipe.predict(X_test)

print(classification_report(y_test, log_pred))

# Tree Pipeline
print("\n===== Tree Pipeline =====\n")
tree_pipe = create_tree_pipeline()
tree_pipe.fit(X_train, y_train)
tree_pred = tree_pipe.predict(X_test)

print(classification_report(y_test, tree_pred))
