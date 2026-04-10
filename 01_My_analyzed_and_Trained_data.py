import pandas as pd
import numpy as np
import matplotlib.pyplot as plt 
import seaborn as sns
from sklearn.preprocessing import OneHotEncoder,StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error,mean_squared_error,r2_score
import warnings

warnings.filterwarnings('ignore')

df = pd.read_csv("airlines_flights_data.csv")

# print(df.shape)
# print(df.head())
# print(df.describe())
# print(df.info())
# print(df[["price", "airline"]].info())

# Making pie chart for different categorical data
# plt.figure(figsize=(10,8))
# df['stops'].value_counts().plot.pie(autopct='%1.1f%%',startangle=90,figsize=(6,6),shadow=True)
# plt.show()

#now making boxplot for different data
# plt.figure(figsize=(10,8))
# sns.boxplot(data=df,x='class',y='price')
# plt.ylabel("Prices")
# plt.title("Prices vs Category data")
# plt.show()

cat_cols = df.select_dtypes(include='string').columns.tolist()
cat_cols.remove('flight')

# print(df['class'].value_counts())
df['class'] = df['class'].map({'Economy':0, 'Business':1})
df['stops'] = df['stops'].map({'one':1,'zero':0,'two_or_more':2})

df['route'] = df['source_city']+'_'+df['destination_city']

# print(df['class'].value_counts())
# print(df.isna().sum())

df.drop(columns=['flight', 'index'], inplace=True)

encoder = OneHotEncoder(sparse_output=False,drop='first')
cat_cols = df.select_dtypes(include='object').columns.tolist()

X = df.drop(columns=['price'])
y = df['price']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Column separation
num_cols = ['duration', 'days_left', 'stops', 'class']
cat_cols = ['airline', 'source_city', 'departure_time',
            'arrival_time', 'destination_city', 'route']

# Preprocessing
preprocessor = ColumnTransformer([
    ('num', StandardScaler(), num_cols),
    ('cat', OneHotEncoder(drop='first', handle_unknown='ignore'), cat_cols)
])

lr_pipeline = Pipeline([
    ('preprocessing',preprocessor),
    ('model',LinearRegression())
])

dt_pipeline = Pipeline([
    ('preprocessing',preprocessor),
    ('model',DecisionTreeRegressor(
        max_depth=10,
        min_samples_split=10,
        random_state=42
    ))
])

rt_pipeline = Pipeline([
    ('preprocessing', preprocessor),
    ('model', RandomForestRegressor(
        n_estimators=200,
        max_depth=15,
        min_samples_split=5,
        n_jobs=-1,
        random_state=42
    ))
])

models = {
    "Linear":lr_pipeline,
    "Decision Tree":dt_pipeline,
    "Random Forest": rt_pipeline,
}


# To get the predictions
# for name, model in models.items():
#     print()
#     model.fit(X_train,y_train)
#     preds = model.predict(X_test)
#     print(f"Model: {name}: ")
#     print("MAE",mean_absolute_error(y_test,preds))
#     print("MSE",mean_squared_error(y_test,preds))
#     print("R2",r2_score(y_test,preds))

# print(X_train.isna().sum().sum())