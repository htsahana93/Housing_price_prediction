import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import cross_val_score
from sklearn.linear_model import LinearRegression

housing = pd.read_csv("housing.csv")

housing["median_income"] = pd.to_numeric(housing["median_income"], errors="coerce")


housing["income_cat"] = pd.cut(housing["median_income"] 
                               ,bins=[0.0,1.5,3.0,4.5,6.0, np.inf],
                               labels = [1,2,3,4,5]
)


split = StratifiedShuffleSplit(n_splits=1,test_size=0.2,random_state=42)

for train_index,test_index in split.split(housing,housing["income_cat"]):
    train_set = housing.loc[train_index].drop("income_cat",axis=1)
    test_set = housing.loc[test_index].drop("income_cat",axis=1)

housing = train_set.copy()

housing_labels = housing["median_house_value"].copy()
housing = housing.drop("median_house_value",axis=1)

#print(housing,housing_labels)

num_attributes = housing.drop("ocean_proximity",axis=1).columns.tolist()
cat_attributes = ["ocean_proximity"]

num_pipeline = Pipeline([
    ("impute" , SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

cat_pipeline = Pipeline([
    ("onehotencoder", OneHotEncoder(handle_unknown="ignore"))
])

full_pipeline = ColumnTransformer([
    ("num_pipeline", num_pipeline, num_attributes),
    ("cat_pipeline", cat_pipeline, cat_attributes)
])

housing_prepared = full_pipeline.fit_transform(housing)
#print(housing_prepared.shape)


linear_regression = LinearRegression()
linear_regression.fit(housing_prepared,housing_labels)
linear_predict = linear_regression.predict(housing_prepared)
linear_rmse = root_mean_squared_error(housing_labels,linear_predict)


decision_tree = DecisionTreeRegressor()
decision_tree.fit(housing_prepared,housing_labels)
dec_tree_predict = decision_tree.predict(housing_prepared)
dec_tree_rmse = root_mean_squared_error(housing_labels,dec_tree_predict)



random_forest = RandomForestRegressor(
    n_estimators=50,       # fewer trees = faster training
    random_state=42,
    n_jobs=-1              # use all CPU cores for speed
)
random_forest.fit(housing_prepared,housing_labels)
random_forest.predict = random_forest.predict(housing_prepared)
random_forest_rmse = root_mean_squared_error(housing_labels,random_forest.predict)


print(
    f"Linear RMSE:\n{pd.Series(linear_rmse).describe()}\n"
    f"Decision Tree RMSE:\n{pd.Series(dec_tree_rmse).describe()}\n"
    f"Random Forest RMSE:\n{pd.Series(random_forest_rmse).describe()}\n"
)

from sklearn.model_selection import cross_val_score
from sklearn.metrics import mean_squared_error
import numpy as np

# Cross-validation for Random Forest
scores = cross_val_score(random_forest, housing_prepared, housing_labels,
                         scoring="neg_mean_squared_error", cv=10)

rmse_scores = np.sqrt(-scores)
print("Cross-validation RMSE:", rmse_scores.mean())
