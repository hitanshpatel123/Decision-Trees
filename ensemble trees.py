from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier
from sklearn.model_selection import cross_val_score, GridSearchCV, cross_val_score
from sklearn.metrics import make_scorer, mean_squared_error, accuracy_score
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier, ExtraTreesRegressor, RandomForestClassifier

############################# regression
df_reg = pd.read_csv("students_reg.csv", sep=";")

X = df_reg.drop(["G3"], axis=1)
y = df_reg["G3"]

reg_tree_mse = DecisionTreeRegressor(criterion="squared_error", max_depth=4, random_state=24)

reg_tree_crossval = cross_val_score(reg_tree_mse, X, y, cv=5, n_jobs= -1)

crossval_mean = reg_tree_crossval.mean()

# making customised score

rmse = make_scorer( mean_squared_error, squared = False, greater_is_better = False, response_method='predict')

rmse_cross_val = cross_val_score(reg_tree_mse, X, y, scoring = rmse, cv = 5, n_jobs = -1)

rmse_crossval_mean = rmse_cross_val.mean()

# random forest
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=24)

random_for_reg = RandomForestRegressor(max_depth = 3, n_jobs = -1, random_state = 32)

random_for_reg.fit(X_train,y_train)
random_regressor_score = random_for_reg.score(X_test,y_test)

# Extra trees

extra_tree_reg = ExtraTreesRegressor(max_depth=9, n_estimators=90, random_state=32)

extra_tree_crossval = cross_val_score(extra_tree_reg, X,y, n_jobs=-1, cv=10)

extra_tree_crossval_mean = extra_tree_crossval.mean()


############################# classification
df_class = pd.read_csv("students_clf.csv", sep=";")

X = df_class.drop(["G3_qual"], axis=1)
y = df_class["G3_qual"]

class_tree_gini = DecisionTreeClassifier(criterion="gini", max_depth=4, random_state=24)

cross_validate_prec_f1 = cross_validate(class_tree_gini, X,y, cv = 10, n_jobs = -1, scoring = ('precision_micro','f1_weighted'))

cross_validate_prec_mean = cross_validate_prec_f1['test_precision_micro'].mean()
cross_validate_f1_mean = cross_validate_prec_f1['test_f1_weighted'].mean()

# grid search
parameters = {
    'criterion': ["gini", "entropy"],
    'class_weight': [None, "balanced"],
    'min_samples_split': [12, 30,  48],
    'max_depth': list(range(3,7)),
    'min_samples_leaf': list(range(9,19,3))
}

grid_recall = GridSearchCV(DecisionTreeClassifier(random_state = 24), param_grid = parameters, scoring= "recall_macro", n_jobs=-1)

grid_recall.fit(X,y)

best_params = grid_recall.best_params_
best_estimator = grid_recall.best_estimator_
best_score = grid_recall.best_score_

# random forest
random_for_class = RandomForestClassifier(max_depth = 3, n_jobs = -1, random_state = 32, n_estimators = 20, oob_score = True)
random_for_class.fit(X,y)
random_for_class_oob = random_for_class.oob_score_

# oob
oob_predictions = random_for_class.oob_decision_function_
student_classes = random_for_class.classes_
oob_clf = pd.DataFrame(oob_predictions, columns = student_classes)

oob_clf['y_pred'] = oob_clf.idxmax(axis=1)
oob_clf['y_test'] = y

oob_accuracy = sum(oob_clf['y_pred'] == oob_clf['y_test'])/len(y)

# optimising
weak_forest_class = RandomForestClassifier(oob_score=True, random_state = 32)

parameters = {
    'max_depth': list(range(9,12)),
    'n_estimators': [80,100]
}

grid_random_class = GridSearchCV(weak_forest_class, param_grid = parameters, n_jobs=-1)

grid_random_class.fit(X,y)

grid_random_class_params = grid_random_class.best_params_
grid_random_class_score = grid_random_class.best_score_
grid_random_class_oob = grid_random_class.best_estimator_.oob_score_
