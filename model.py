import pandas as pd
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import r2_score

data = {
    "X": [1,2,3,4,5],
    "Y": [2,4,6,8,10]
}

df = pd.DataFrame(data)

X = df[['X']]
y = df['Y']

model = DecisionTreeRegressor()
model.fit(X, y)

pred = model.predict(X)

print("Decision Tree R2 Score:", r2_score(y, pred))



