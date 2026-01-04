import pandas as pd 
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error,mean_squared_error

data = pd.read_csv("data/sales_data.csv")
print(data.head())
x = data[['Price','Quantity']]
y =data['Sales']
X_train,X_test,y_train,y_test = train_test_split(x,y,test_size=0.2,random_state=42)
model = LinearRegression()
model.fit(X_train,y_train)
y_pred = model.predict(X_test)
print("MAE:",mean_absolute_error(y_test,y_pred))
print("MSE:",mean_squared_error(y_test,y_pred))
new_data = pd.DataFrame({"Price":[160],"Quantity":[5]})
prediction = model.predict(new_data)
print("predicted Sales :",prediction[0])
