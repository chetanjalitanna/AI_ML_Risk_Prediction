#Random Forest Implementation
#Importing libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import warnings
import joblib

from sklearn.model_selection import train_test_split, RandomizedSearchCV, StratifiedKFold, cross_validate
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, precision_score, recall_score,f1_score,roc_curve, roc_auc_score
from sklearn.preprocessing import OneHotEncoder #LabelEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

#import seaborn as sns
from pathlib import Path

warnings.filterwarnings('ignore')

#Import Dataset
file_path = Path(__file__).resolve().parent.parent / "data" / "project_management_synthetic.xlsx"
df=pd.read_excel(file_path)
#df=pd.read_excel("../data/project_management_synthetic.xlsx")

print("head")
print(df.head())

#Encode Project Status
#LabelEncoder
#le_projectstatus = LabelEncoder()
#df['project_status'] = le_projectstatus.fit_transform(df['project_status'])
#print(df['project_status'])
                                
#OneHotEncoder
#encoder_projectstatus=OneHotEncoder(sparse_output=False, handle_unknown ='ignore')

#encoded_projectstatus=encoder_projectstatus.fit_transform(df[['project_status']])

#encoded_df = pd.DataFrame(encoded_projectstatus, columns = encoder_projectstatus.get_feature_names_out(['project_status']),index=df.index)


#df=pd.concat([df.drop('project_status', axis=1),encoded_df], axis=1)

#print(df.columns)

#Define the raw features (X) and Target(y) before encoding / scaling
numeric_features= ['team_size_count',
        'requirement_changes_count',
        'open_blockers_count',
        'planned_duration_days']

categorical_features = ['project_status']

X = df[numeric_features + categorical_features]

#X = df[['team_size_count',
 #       'requirement_changes_count',
  #      'open_blockers_count',
   #     'planned_duration_days',
        #'project_status']]
    #    'project_status_completed',
     #   'project_status_hold',
      #  'project_status_inprogress']]
        #'actual_duration_days']]

y = df['high_risk_flag']

#Splitting Dataset
#Split Dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=29, stratify=y)

#Random Forest Regressor Model
#regressor = RandomForestRegressor(n_estimators=100,
  #                                random_state=42,
 #                                 oob_score=True)
#regressor.fit(X_train, y_train)

#Build ColumnTransformer (fits strictly on X_train when pipeline.fit is called)
preprocessor = ColumnTransformer(transformers= [(
    "num", "passthrough",
    numeric_features),("cat",
                       OneHotEncoder(sparse_output=False,
                                     handle_unknown="ignore"),
                       categorical_features,),])

#Bundle Preprocessor + Classifier into a single pipeline
pipeline = Pipeline(steps = [("preprocessor",preprocessor),
                             ("classifier",RandomForestClassifier(n_estimators = 100,random_state=42))])


#Define the hyperparameter search space must start with Classifier__
param_dist = {
    "classifier__n_estimators":(50, 100, 150, 200),
    "classifier__max_depth": [2, 3, 4, 5, 6, None],
    "classifier__min_samples_split":(2, 5, 10),
    "classifier__min_samples_leaf":(1, 2, 4, 6),
    "classifier__max_features": ["sqrt", "log2", None],
}
    
#K fold Validation
skf=StratifiedKFold(n_splits=5, shuffle=True, random_state=29)

#Configure RandomizedSearchCV (tests 10 combinations across  folds)
random_search=RandomizedSearchCV(
    estimator=pipeline,param_distributions=param_dist,
    n_iter=10,
    cv=skf,
    #scoring="f1", #or "roc_auc" - optimizes balance of Precision and Recall

    scoring=["accuracy","precision","recall","f1","roc_auc"],
    refit="f1",
    random_state=29,
    n_jobs=1,
    )

#Fit strictly on X_train, y_train
random_search.fit(X_train, y_train)

#Extract the best tuned pipeline and inspect what it chose
best_pipeline=random_search.best_estimator_
best_idx=random_search.best_index_

print("Best Hyperparameters: ", random_search.best_params_)
#print(f"Best 5-fold CV F1 Score: {random_search.best_score_:.2f}")

print(
    f"Best CV Accuracy: {random_search.cv_results_['mean_test_accuracy'][best_idx]:.2f}"
    )

print(
    f"Best CV Precision: {random_search.cv_results_['mean_test_precision'][best_idx]:.2f}"
    )

print(
    f"Best CV Recall: {random_search.cv_results_['mean_test_recall'][best_idx]:.2f}"
    )

print(f"Best CV F1: {random_search.cv_results_['mean_test_f1'][best_idx]:.2f}")
print(f"Best CV ROC-AUC: {random_search.cv_results_['mean_test_roc_auc'][best_idx]:.2f}")
    



#cv_results = cross_validate (pipeline, X, y,cv=skf, scoring=["accuracy","precision","recall","f1","roc_auc"],)
#print(f"CV Accuracy: {cv_results['test_accuracy'].mean():.2f} (+/-"
 #     f"{cv_results['test_accuracy'].std():.2f})"
  #    )

#print(f"CV Precision: {cv_results['test_precision'].mean():.2f}(+/-"
 #     f"{cv_results['test_precision'].std():.2f} )")

#print(f"CV Recall: {cv_results['test_recall'].mean():.2f}(+/-"
 #     f"{cv_results['test_recall'].std():.2f})")

#print(f"CV F1: {cv_results['test_f1'].mean():.2f}(+/-"
 #     f"{cv_results['test_f1'].std():.2f})")

#print(f"CV ROC-AUC: {cv_results['test_roc_auc'].mean():.2f}(+/-"
 #     f"{cv_results['test_roc_auc'].std():.2f})")

#Train the pipeline and Save to .pkl
#pipeline.fit(X_train, y_train)
#joblib.dump(pipeline, "model_3_pipeline.pkl")

#Save the entire trained Pipeline (includes Scaler + encoder +model)
pkl_file_path = Path(__file__).resolve().parent.parent / "models" / "model_3_pipeline.pkl" 
joblib.dump(best_pipeline,pkl_file_path)
#joblib.dump(best_pipeline,"../models/model_3_pipeline.pkl")

#Making predictions and evaluating
y_pred = best_pipeline.predict(X_test)

                    
#Random forest Classifier
#rf_classifier = RandomForestClassifier(n_estimators=100, random_state=42)
#rf_classifier.fit(X_train, y_train)

#Making predictions and Evaluating

                                  
#print("Out-Of-Bag Score: ", regressor.oob_score_)

#y_pred=regressor.predict(X_test)
#y_pred = rf_classifier.predict(X_test)

#Accuracy Score
accuracy = accuracy_score (y_test,y_pred)
classification_rep = classification_report(y_test,y_pred)

print(f"Accuracy: {accuracy:.2f}")
#print("\n Classification Report: \n", classification_rep)

sample=X_test.iloc[0:1]
prediction=best_pipeline.predict(sample)
risk_label = "High Risk" if prediction[0]==1 else "Low Risk"

sample_dict=sample.iloc[0].to_dict()
print(f"\n Sample Project: {sample_dict}")
print(f"Risk Prediction: {risk_label}")


#Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
print(f"Confusion Matrix: {cm}")

#Precision Score
precision=precision_score(y_test, y_pred)
print(f"Precision: {round(precision, 2)}")

#Recall Score
recall = recall_score (y_test,y_pred)
print(f"Recall: {round(recall,2)}")

#F1 Score
f1= f1_score(y_test, y_pred)
print(f"f1_score: {round(f1,2)}")

#ROC_AUC Score
#y_prob=rf_classifier.predict_proba(X_test)[:,1]
y_prob=best_pipeline.predict_proba(X_test)[:,1]
fpr,tpr,thresholds = roc_curve(y_test, y_prob)
roc_auc=roc_auc_score(y_test, y_prob)
print(f"ROC AUC Score: {round(roc_auc,2)}")

#Visualization
plt.figure()
plt.plot(fpr,tpr,label=f"ROC Curve (AUC = {roc_auc:.2f})")
plt.plot([0,1], linestyle="--")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("Random Forest ROC Curve")
ROC_file_path = Path(__file__).resolve().parent.parent / "docs" / "RandomForest_ROC.png" 
plt.savefig(ROC_file_path,bbox_inches="tight", dpi=150)

#plt.savefig("../docs/RandomForest_ROC.png", bbox_inches="tight", dpi=150)
plt.close()
#plt.show()

importance = best_pipeline.named_steps["classifier"].feature_importances_
encoded_feature_names=best_pipeline.named_steps["preprocessor"].get_feature_names_out()

plt.figure(figsize =(8,5))
plt.bar(encoded_feature_names, importance)

plt.title("Project Risk Factor Importance")
           
plt.ylabel("Importance")
plt.xticks(rotation=45,ha="right")
plt.tight_layout()
#plt.show()

#mse=mean_squared_error(y_test,y_pred)
#print("Mean Squared Error: ", mse)
#r2=r2_score(y_test,y_pred)
#print("R-squared: ", r2)

#Visualizing
#X_grid=np.arange(min(X['team_size_count']),
 #                max(X['team_size_count']),
  #                   0.01).reshape(-1,1)
#plt.scatter(X['team_size_count'],y,color='blue',label="Actual Data")
#plt.plot(X_grid,regressor.predict(X_grid),color='green',label="Random Forest Prediction")

#plt.title("Random Forest Regression Results")
#plt.xlabel("Position Level")
#plt.ylabel("Salary")
#plt.legend()
#plt.show()
           
