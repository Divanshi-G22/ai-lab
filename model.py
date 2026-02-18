#linear regression model-->

import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

data = {
    "X": [1,2,3,4,5],
    "Y": [2,4,6,8,10]
}

df = pd.DataFrame(data)

X = df[['X']]
y = df['Y']

model = LinearRegression()
model.fit(X, y)

pred = model.predict(X)

print("R2 Score:", r2_score(y, pred))


#Modify code to add feature scaling.-->

from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

model.fit(X_scaled, y)
pred = model.predict(X_scaled)


