import pandas as pd
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split
import joblib

df = pd.read_csv('digits_sample.csv')

X = df[['feature_1', 'feature_2', 'feature_3', 'feature_4']]
y = df['label']

model = KNeighborsClassifier(n_neighbors=3)
model.fit(X, y)

joblib.dump(model, 'knn_model.pkl')
