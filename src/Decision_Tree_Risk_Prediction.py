#Decision Tree Implementation - Risk Integration

#Importing Libraries
import numpy as np
import pandas as pd

from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, precision_score, recall_score,f1_score,roc_curve, roc_auc_score
from sklearn.preprocessing import  OneHotEncoder #LabelEncoder
from sklearn.model_selection import train_test_split, RandomizedSearchCV, StratifiedKFold, cross_validate
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

import matplotlib.pyplot as plt
import joblib
from pathlib import Path

def importdata():
    file_path = Path(__file__).resolve().parent.parent / "data" / "project_management_synthetic.xlsx"
    df=pd.read_excel(file_path)
    #df=pd.read_excel("../data/project_management_synthetic.xlsx")
    #print("Dataset Length: ", len(df))
    #print("Dataset Shape: ", df.shape)
    #print("Dataset Head: \n",df.head())
    return df


def splitdataset(df):
    #Encode Project Status
    #Label Encoder
    #le_projectstatus = LabelEncoder()
    #df['project_status'] = le_projectstatus.fit_transform(df['project_status'])
    #print(df['project_status'])

    #OneHotEncoder
    #encoder_projectstatus=OneHotEncoder(sparse_output=False, handle_unknown ='ignore')

    #encoded_projectstatus=encoder_projectstatus.fit_transform(df[['project_status']])

    #encoded_df = pd.DataFrame(encoded_projectstatus, columns = encoder_projectstatus.get_feature_names_out(['project_status']),index=df.index)

    #df=pd.concat([df.drop('project_status', axis=1),encoded_df], axis=1)

    #print(df.columns)

    numeric_features = ['team_size_count',
        'requirement_changes_count',
        'open_blockers_count',
        'planned_duration_days']

    categorical_features = ["project_status"]

    X=df[numeric_features + categorical_features]
    y=df["high_risk_flag"]

    

                            
    #X = df[['team_size_count',
     #   'requirement_changes_count',
      #  'open_blockers_count',
       # 'planned_duration_days',
           # 'project_status'
        #    'project_status_completed',
        #'project_status_hold',
        #'project_status_inprogress']]
        #'actual_duration_days']]
    #print(X)
    #y = df['high_risk_flag']
    #print(y)

    X_train, X_test, y_train, y_test = train_test_split(X,y, test_size=0.25, random_state=29, stratify = y)
    return X,y,X_train,X_test, y_train, y_test, numeric_features, categorical_features

def build_pipeline(criterion, numeric_features, categorical_features):
    preprocessor = ColumnTransformer(
        transformers = [("num", "passthrough", numeric_features),
                        ("cat",
                         OneHotEncoder(sparse_output=False, handle_unknown="ignore"),
                         categorical_features,),])
    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "classifier",
                DecisionTreeClassifier(
                    criterion=criterion,
                    random_state=100,
                    max_depth=3,
                    min_samples_leaf=5,),),])


def train_using_gini(X_train,y_train,numeric_features, categorical_features):
    clf_gini=build_pipeline("gini", numeric_features, categorical_features)
    clf_gini.fit(X_train, y_train)
    return clf_gini

 #   clf_gini=DecisionTreeClassifier(criterion="gini",random_state=100, max_depth=3,min_samples_leaf=5)
 #   clf_gini.fit(X_train,y_train)
  #  return clf_gini

def train_using_entropy(X_train, y_train, numeric_features, categorical_features):
    clf_entropy = build_pipeline("entropy", numeric_features, categorical_features)

    #Define the Decision Tree hyperparameter search space must start with Classifier__
    param_dist = {
    "classifier__criterion":["gini","entropy"],
    "classifier__max_depth":[2,3,4,5,6,None],
    "classifier__min_samples_split":[2,5,10,15],
    "classifier__min_samples_leaf":[1,2,4,6,8],}

    #K fold Validation
    skf=StratifiedKFold(n_splits=5, shuffle=True, random_state=29)

    #Configure RandomizedSearchCV (tests 10 combinations across  folds)
    random_search=RandomizedSearchCV(
    estimator=clf_entropy,param_distributions=param_dist,
    n_iter=15,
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
    


    #cv_results = cross_validate (clf_entropy, X, y,cv=skf, scoring=["accuracy","precision","recall","f1","roc_auc"],)
    #print(f"CV Accuracy: {cv_results['test_accuracy'].mean():.2f} (+/-"
     # f"{cv_results['test_accuracy'].std():.2f})"
      #)

    #print(f"CV Precision: {cv_results['test_precision'].mean():.2f}(+/-"
     # f"{cv_results['test_precision'].std():.2f} )")

    #print(f"CV Recall: {cv_results['test_recall'].mean():.2f}(+/-"
     # f"{cv_results['test_recall'].std():.2f})")

    #print(f"CV F1: {cv_results['test_f1'].mean():.2f}(+/-"
     # f"{cv_results['test_f1'].std():.2f})")

    #print(f"CV ROC-AUC: {cv_results['test_roc_auc'].mean():.2f}(+/-"
     # f"{cv_results['test_roc_auc'].std():.2f})")

   # clf_entropy.fit(X_train,y_train)
    return best_pipeline

   # clf_entropy = DecisionTreeClassifier(criterion="entropy",random_state=100,max_depth=3,min_samples_leaf=5)
   # clf_entropy.fit(X_train,y_train)
    #return clf_entropy

def prediction(X_test, clf_object):
    y_pred = clf_object.predict(X_test)
   # print("Predicted Values: \n", y_pred)
    return y_pred

def cal_accuracy(y_test, y_pred):
    print("\n Confusion Matrix: \n", confusion_matrix (y_test,y_pred))
    print("\n Accuracy: ", round(accuracy_score(y_test,y_pred)*100,2))
   # print("\n Classification Report: \n", classification_report(y_test,y_pred))

#def plot_decision_tree(clf_object,feature_names, class_names):
def plot_decision_tree(clf_pipeline):
    #Extract the trained tree and encoded feature names from the pipeline
    tree_model = clf_pipeline.named_steps["classifier"]
    feature_names = clf_pipeline.named_steps["preprocessor"].get_feature_names_out()
    
    plt.figure(figsize=(15,10))
    plot_tree(tree_model, filled=True, feature_names = feature_names,
              class_names=["Low Risk", "High Risk"],
              rounded = True,
              )
    #plt.savefig("DecisionTree_structure.png",bbox_inches = "tight", dpi=150)
    #plt.close()
    #plot_tree(clf_object, filled=True, feature_names=feature_names,class_names=class_names,rounded=True)
  #  plt.show()

if __name__ == "__main__":
    data = importdata()
    X,y,X_train, X_test, y_train,y_test, num_cols, cat_cols=splitdataset(data)

    print("\n-----Training using Gini ---")
    clf_gini=train_using_gini(X_train,y_train, num_cols, cat_cols)
    y_pred_gini=prediction(X_test,clf_gini)
    cal_accuracy(y_test,y_pred_gini)

    print("\n ----- Training using Entropy ----")
    clf_entropy=train_using_entropy(X_train,y_train, num_cols, cat_cols)
    y_pred_entropy=prediction(X_test, clf_entropy)
    cal_accuracy(y_test,y_pred_entropy)

    #Save the best tuned Decision Tree pipeline for Dashboard live Prediction
    pkl_file_path = Path(__file__).resolve().parent.parent / "models" / "model_2_pipeline.pkl" 
    joblib.dump(clf_entropy,pkl_file_path)
    #joblib.dump(clf_entropy, "../models/model_2_pipeline.pkl")

                    
    #print(X.columns)
    #plot_decision_tree(clf_gini,X.columns,['Low Risk','High Risk'])
          
                    
# Train the Decision Tree model using Gini Index
#model = DecisionTreeClassifier(
 #   criterion="gini",
  #  random_state=100,
   # max_depth=3,
   # min_samples_leaf=5
#)

#model.fit(X_train, y_train)
#Make Predictions
#y_pred = clf_gini.predict(X_test)
#y_pred

#Model Evaluation Summary (Gini Pipeline)
y_pred = clf_entropy.predict(X_test)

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
y_prob=clf_entropy.predict_proba(X_test)[:,1]
fpr,tpr,thresholds = roc_curve(y_test, y_prob)
roc_auc=roc_auc_score(y_test, y_prob)
print(f"ROC AUC Score:  {round(roc_auc,2)}")

plt.figure()
plt.plot(fpr,tpr,label=f"ROC Curve (AUC = {roc_auc:.2f})")
plt.plot([0,1], linestyle="--")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("Decision Tree ROC Curve")
plt.legend()
ROC_file_path = Path(__file__).resolve().parent.parent / "docs" / "DecisionTree_ROC.png" 
plt.savefig(ROC_file_path,bbox_inches="tight", dpi=150)
#plt.savefig("../docs/DecisionTree_ROC.png",bbox_inches="tight", dpi=150)
plt.close()
#plt.show()

