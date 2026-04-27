from preprocessing import load_data, split_data, scale_data

df = load_data("data/breast_cancer.csv")

X_train, X_test, y_train, y_test = split_data(df)

X_train, X_test, scaler = scale_data(X_train, X_test)

print("Treino:", X_train.shape)
print("Teste:", X_test.shape)
