from preprocessing import load_data, split_data, scale_data
from model import train_model, train_tree_model, evaluate_model
from metrics_plot import plot_confusion_matrix
from metrics_saver import save_metrics
from model_comparison import save_model_comparison
from feature_importance import plot_feature_importance

# Carrega os dados
df = load_data("data/breast_cancer.csv")

# Guarda os nomes das features ANTES do scaling
feature_names = df.drop("diagnosis", axis=1).columns

# Split treino/teste
X_train, X_test, y_train, y_test = split_data(df)

# Scaling
X_train, X_test, _ = scale_data(X_train, X_test)

# ================= Logistic Regression =================
print("\n===== Logistic Regression =====\n")

log_model = train_model(X_train, y_train)
acc_log, report_log = evaluate_model(log_model, X_test, y_test)

print(f"Acurácia: {acc_log:.4f}\n")
print(report_log)

plot_confusion_matrix(
    log_model,
    X_test,
    y_test,
    "Logistic Regression - Confusion Matrix",
    "logistic_confusion_matrix.png",
)

# ================= Decision Tree =================
print("\n===== Decision Tree =====\n")

tree_model = train_tree_model(X_train, y_train)
acc_tree, report_tree = evaluate_model(tree_model, X_test, y_test)

print(f"Acurácia: {acc_tree:.4f}\n")
print(report_tree)

plot_confusion_matrix(
    tree_model,
    X_test,
    y_test,
    "Decision Tree - Confusion Matrix",
    "tree_confusion_matrix.png",
)

# Feature Importance
plot_feature_importance(tree_model, feature_names)

# Salva métricas e comparação
save_metrics(acc_log, report_log, acc_tree, report_tree)
save_model_comparison(log_model, tree_model, X_test, y_test)
