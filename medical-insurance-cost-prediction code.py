import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error,mean_squared_error
import numpy as np
data=pd.read_csv('insurance.csv')
X=data[['smoker','bmi','age','children','sex']]
X=pd.get_dummies(X,drop_first=True,dtype=int)
X['bmi_squared']=X['bmi']**2
X['smoker_bmi']=X['smoker_yes']*X['bmi']
Y=data[['charges']]
model=LinearRegression()
X_train,X_test,Y_train,Y_test=train_test_split(X,Y,test_size=0.2,random_state=42)
model.fit(X_train,Y_train)
age=int(input('enter the age'))
sex=int(input('enter your gender (1-->male , 0-->female)'))
children=int(input('write the number of childrens'))
bmi=float(input('enter your bmi'))
smokeing=int(input('enter youre a somker or not (yes-->1,no-->0)'))
user_data = pd.DataFrame({
    'smoker_yes': [smokeing],
    'bmi': [bmi],
    'age': [age],
    'children': [children],
    'sex_male': [sex],
    'bmi_squared':[bmi**2],
    'smoker_bmi':[smokeing*bmi]
})[X_train.columns]
print("Predicted Charges:", model.predict(user_data))
new_prediction=model.predict(X_test)
print('test mae',mean_absolute_error(Y_test,new_prediction))
print('test mse',mean_squared_error(Y_test,new_prediction))
print('test rmse',np.sqrt(mean_squared_error(Y_test,new_prediction)))
print('now for train or memorized error')
new_prediction1=model.predict(X_train)
print('train mae',mean_absolute_error(Y_train,new_prediction1))
print('train mse',mean_squared_error(Y_train,new_prediction1))
print('train rmse',np.sqrt(mean_squared_error(Y_train,new_prediction1)))

# 1. Scatter plot of Actual vs. Predicted charges
# plt.scatter(Y_train, new_prediction1, color='blue', alpha=0.6, label='Predictions')
plt.scatter(Y_test,new_prediction,color='green',alpha=0.6, label='Predictions')
# 2. Diagonal "Perfect Prediction" reference line
plt.plot([Y_test.min(), Y_test.max()], [Y_test.min(), Y_test.max()], color='red', linestyle='--', label='Perfect Fit')

plt.title('Actual vs. Predicted Insurance Charges')
plt.xlabel('Actual Charges ($)')
plt.ylabel('Predicted Charges ($)')
plt.legend()
plt.grid(True)
plt.show()







