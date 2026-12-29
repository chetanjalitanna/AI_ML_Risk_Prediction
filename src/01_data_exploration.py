#Logistic Regression
#Importing Libraries

import numpy as np
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, OneHotEncoder #,LabelEncoder
from sklearn.model_selection import train_test_split, RandomizedSearchCV, StratifiedKFold, cross_validate
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, precision_score, recall_score,f1_score,roc_curve, roc_auc_score
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
import matplotlib.pyplot as plt
import joblib
from pathlib import Path


#Import Dataset
file_path = Path(__file__).resolve().parent.parent / "data" / "project_management_synthetic.xlsx"
df=pd.read_excel(file_path)
#df=pd.read_excel("../data/project_management_synthetic.xlsx")
print("head")
print(df.head())

print("shape")
print(df.shape)

print("info")
print(df.info())

print ("Sum")
print(df.isnull().sum())

pd.set_option('display.max_columns', None)

print("Describe")
print(df.describe())

ax = df["high_risk_flag"].value_counts().sort_index().plot(
    kind="bar", color=["#4c72b0", "#dd8452"], rot=0
)
ax.set_xticklabels(["Low Risk (0)", "High Risk (1)"])
plt.title("Distribution of Project Risk Flag (N = 100)")
plt.ylabel("Number of Projects")
plt.savefig("Risk_Distribution.png", bbox_inches="tight", dpi=150)
plt.close()

#handling missing values
#numeric value imputation with mean
#Requirement Changes (x) Vs Actual Duration (y)

#x['requirement_changes'] = x['requirement_changes'].fillna(x['requirement_changes'].mean())

#Encode Project Status
#LabelEncoder
#le_projectstatus = LabelEncoder()
#df['project_status'] = le_projectstatus.fit_transform(df['project_status'])
#print(df['project_status'])

#Define the Raw Features (X) and Target (y) before any encoding / scaling
numeric_features = ['team_size_count',
        'requirement_changes_count',
        'open_blockers_count',
        'planned_duration_days']

categorical_features = ["project_status"]

X= df[numeric_features + categorical_features]

y = df['high_risk_flag']

#OneHotEncoder
#encoder_projectstatus=OneHotEncoder(sparse_output=False, handle_unknown ='ignore')

#encoded_projectstatus=encoder_projectstatus.fit_transform(df[['project_status']])

#encoded_df = pd.DataFrame(encoded_projectstatus, columns = encoder_projectstatus.get_feature_names_out(['project_status']),index=df.index)

#df=pd.concat([df.drop('project_status', axis=1),encoded_df], axis=1)

#print(df.columns)

#X = df[['team_size_count',
 #       'requirement_changes_count',
  #      'open_blockers_count',
   #     'planned_duration_days',
        #'project_status',
    #    'project_status_completed',
     #   'project_status_hold',
      #  'project_status_inprogress']]
        #'actual_duration_days']]

#y = df['high_risk_flag']


#Split into training (75%) and testing(25%) sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=29, stratify=y)

#Build ColumnTransformer (fits stricly on X_train when pipeline.fit is called]
preprocessor = ColumnTransformer(transformers = [("num", StandardScaler(), numeric_features),
                                 ("cat", OneHotEncoder(sparse_output =False,handle_unknown="ignore"),
                                  categorical_features,),])






#Bundle Preprocessor + Classifier into a single pipeline
pipeline = Pipeline(steps =[("preprocessor",preprocessor),
                            ("classifier", LogisticRegression(max_iter=100)),])

#Define the hyperparameter search space must start with Classifier__
param_dist = {
    "classifier__C":[0.01, 0.1,1,5,10,50,100],
    "classifier__solver":["lbfgs", "liblinear"],
    "classifier__max_iter":[100,300,500],}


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
    #  f"{cv_results['test_accuracy'].std():.2f})"
     # )

#print(f"CV Precision: {cv_results['test_precision'].mean():.2f}(+/-"
 #     f"{cv_results['test_precision'].std():.2f} )")

#print(f"CV Recall: {cv_results['test_recall'].mean():.2f}(+/-"
 #     f"{cv_results['test_recall'].std():.2f})")

#print(f"CV F1: {cv_results['test_f1'].mean():.2f}(+/-"
 #     f"{cv_results['test_f1'].std():.2f})")

#print(f"CV ROC-AUC: {cv_results['test_roc_auc'].mean():.2f}(+/-"
 #     f"{cv_results['test_roc_auc'].std():.2f})")



#Feature Scaling
#scaler=StandardScaler()
#X_train = scaler.fit_transform(X_train)
#X_test = scaler.transform(X_test)

#Train the logistic regression model
#model=LogisticRegression(max_iter = 100)
#model.fit(X_train, y_train)

#Train the Pipeline
#pipeline.fit(X_train,y_train)

#Save the entire trained Pipeline (includes Scaler + encoder +model)
pkl_file_path = Path(__file__).resolve().parent.parent / "models" / "model_1_pipeline.pkl" 
joblib.dump(best_pipeline,pkl_file_path)
#joblib.dump(best_pipeline,"models/model_1_pipeline.pkl")

#Make Predictions and Evaluate
y_pred=best_pipeline.predict(X_test)

#y_pred = model.predict(X_test)
#y_pred

#Model Evaluation
#Accuracy Score
accuracy = accuracy_score(y_test, y_pred)
print(f"accuracy: {round(accuracy,2)}")

#Confusion matrix
cm=confusion_matrix(y_test,y_pred)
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
y_prob=best_pipeline.predict_proba(X_test)[:,1]
fpr,tpr,thresholds = roc_curve(y_test, y_prob)
roc_auc=roc_auc_score(y_test, y_prob)
print(f"ROC AUC Score: {round(roc_auc,2)}")

plt.figure()
plt.plot(fpr,tpr,label=f"ROC Curve (AUC = {roc_auc:.2f})")
plt.plot([0,1], linestyle="--")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("Logistic Regression ROC Curve")
plt.legend()
ROC_file_path = Path(__file__).resolve().parent.parent / "docs" / "LogisticRegression_ROC.png" 
plt.savefig(ROC_file_path,bbox_inches="tight", dpi=150)
#plt.savefig("../docs/LogisticRegression_ROC.png",bbox_inches="tight", dpi=150)
plt.close()
#plt.show()
  
                       

#df["high_risk"].value_counts().plot(kind="bar")
#plt.title("Project Risk Distribution")
#plt.xlabel("Risk")
#plt.ylabel("Projects")
#plt.show()
