# Crop_Recommendation_Final: script version. Each "# %%" line starts a notebook cell.

# %% [markdown]
# # Crop Recommendation Using Machine Learning
# 
# Final model notebook for the system proposal on machine-learning crop recommendation from soil and environmental conditions (Zetech University, Department of ICT and Engineering). Case study: Agri-Smart Cooperative.
# 
# The dataset has no location column, so the models are **location-neutral**: they match the values entered to the conditions each crop usually grows in. Dataset source: *[add dataset source and citation]*.
# 
# | Proposal objective | Where it is answered |
# |---|---|
# | 1. Identify the factors that influence crop selection | Section 6 (feature importance) and Section 3 |
# | 2. Analyse the relationships between the factors and crop suitability | Section 3 (exploratory analysis, crop profiles) |
# | 3. Develop models for crop selection | Section 5 (six models) |
# | 4. Evaluate the models and present recommendations to users | Sections 7 to 10, and the dashboard (`app.py`) |
# 
# **How to run:** put `Crop_recommendation.csv` in the same folder as this notebook, then use *Kernel > Restart & Run All*. Required packages: `pandas numpy scikit-learn xgboost matplotlib seaborn scipy joblib` (see `requirements.txt`). The last section saves `crop_model.joblib`, which the dashboard reads.

# %%
# Setup: libraries and settings used across the notebook
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

warnings.filterwarnings("ignore")
RANDOM_STATE = 42
DATA_PATH = Path("Crop_recommendation.csv")   # keep the CSV next to this notebook
MODEL_PATH = Path("crop_model.joblib")        # written in Section 9, read by app.py

# %% [markdown]
# ## 1. Load the data and check quality

# %%
df = pd.read_csv(DATA_PATH)

# %%
df

# %%
# remove the empty columns that came with the CSV (named 'Unnamed: ...')
df = df.loc[:, ~df.columns.str.startswith('Unnamed')]

# %%
df.head()

# %%
df.label.value_counts()

# %%
df.isnull().sum()

# %%
df.info()

# %%
df

# %%
df.shape

# %%
df.describe()

# %%
df.duplicated().sum()

# %%
df.label.nunique()

# %%
#Bar chart for recommended crops
df.label.value_counts().plot(kind='bar',figsize=(12,5))
plt.title('Distribution of Recommended Crops')
plt.xlabel('Crop')
plt.ylabel('Number of Observations')
plt.xticks(rotation=45)
plt.show()

# %% [markdown]
# The crops have the same number of observations, therefore the dataset is balanced with respect with to the target classes

# %%
df[df["Nitrogen"]>100]

# %% [markdown]
# there are 294 rows with more than 100 nitrogen

# %%
df[df["rainfall"]>200]

# %%
df[df["ph"]<5]

# %%
df.ph.mean()

# %%
df.ph.median()

# %%
df.ph.max()

# %%
df.ph.min()

# %%
df.Nitrogen.max()

# %%
df.Nitrogen.min()

# %%
df.Nitrogen.mean()

# %%
df[(df["Nitrogen"]>100)&(df["rainfall"]>200)]
# there is no nitrogen that is more than 100 and same time rainfall that exceeds 200

# %%
(df["label"]=="rice").sum()
#in 100 observation rice is recommended as the crop

# %% [markdown]
# ## 2. Outlier check (IQR method)

# %%
sns.boxplot(y='temperature',data=df)

# %%
Q1=df.temperature.quantile(0.25)
Q1

# %%
Q3=df.temperature.quantile(0.75)
Q3

# %%
IQR=Q3-Q1
IQR

# %%
lower_limit=Q1-1.5*IQR
lower_limit

# %%
upper_limit=Q3+1.5*IQR
upper_limit

# %%
df[(df.temperature<lower_limit)|(df.temperature>upper_limit)]

# %%
#df[(df.temperature>lower_limit)&(df.temperature<upper_limit)]

# %%
sns.boxplot(y='humidity',data=df)

# %%
Q1=df.humidity.quantile(0.25)
Q3=df.humidity.quantile(0.75)
IQR=Q3-Q1
lower_limit=Q1-1.5*IQR
upper_limit=Q3+1.5*IQR
df[(df.humidity<lower_limit)|(df.humidity>upper_limit)]

# %%
sns.boxplot(y='ph',data=df)

# %%
Q1=df.ph.quantile(0.25)
Q3=df.ph.quantile(0.75)
IQR=Q3-Q1
lower_limit=Q1-1.5*IQR
upper_limit=Q3+1.5*IQR
df[(df.ph<lower_limit)|(df.ph>upper_limit)]

# %%
#df=df[(df.ph>lower_limit)&(df.ph<upper_limit)]

# %%
sns.boxplot(y='rainfall',data=df)

# %%
Q1=df.rainfall.quantile(0.25)
Q3=df.rainfall.quantile(0.75)
IQR=Q3-Q1
lower_limit=Q1-1.5*IQR
upper_limit=Q3+1.5*IQR
df[(df.rainfall<lower_limit)|(df.rainfall>upper_limit)]

# %%
sns.boxplot(y='phosphorus',data=df)

# %%
Q1=df.phosphorus.quantile(0.25)
Q3=df.phosphorus.quantile(0.75)
IQR=Q3-Q1
lower_limit=Q1-1.5*IQR
upper_limit=Q3+1.5*IQR
df[(df.phosphorus<lower_limit)|(df.phosphorus>upper_limit)]

# %%
sns.boxplot(y='Nitrogen',data=df)

# %%
sns.boxplot(y='potassium',data=df)

# %%
Q1=df.potassium.quantile(0.25)
Q3=df.potassium.quantile(0.75)
IQR=Q3-Q1
lower_limit=Q1-IQR*1.5
upper_limit=Q3+IQR*1.5
df[(df.potassium<lower_limit)|(df.potassium>upper_limit)]

# %% [markdown]
# ### Outlier decision
# 
# The IQR checks flag some values in several factors. They are **kept**: they are real readings for crops whose natural range differs from the rest (check the `label` column of the flagged rows), not recording errors, and removing them would remove whole examples of those crops. The commented-out filtering lines are left in place for reference.

# %% [markdown]
# ## 3. Exploratory analysis: how the factors relate to each crop (Objective 2)

# %%
df.label.value_counts()

# %%
df.label=df.label.str.strip()

# %%
df.duplicated().sum()

# %%
df.temperature.max()

# %%
df.temperature.min()

# %%
df.temperature.mean()

# %%
df.describe()

# %%
df.groupby('label')['Nitrogen'].sum()

# %%
df.groupby('label')['rainfall'].sum().sort_values(ascending=False)

# %%
df.groupby('label')['temperature'].sum().sort_values(ascending=False)

# %%
df.groupby('label')['potassium'].sum().sort_values(ascending=True)

# %%
df.groupby('label')['humidity'].max()

# %%
df.groupby('label')['phosphorus'].sum().sort_values(ascending=True)

# %%
df.groupby('label')['ph'].mean().sort_values(ascending=False)

# %%
plt.figure(figsize=(22,10))
sns.barplot(x='label',y='phosphorus',data=df)
plt.title('A BarPlot of Label and Phosphorous',fontsize=28,fontname='Algerian')
plt.xlabel('Label',fontsize=20,c='red')
plt.ylabel('Phosphorous',fontsize=20,c='blue')
plt.xticks(rotation=45)
plt.show()

# %%
plt.figure(figsize=(15,8))
sns.histplot(x="temperature",kde=True,data=df)
plt.title("Distribution of Temperature",fontsize=18)
plt.xlabel('Temperature',fontsize=12)
plt.ylabel('Counts',fontsize=12)
plt.show()

##### the distribution is slightly left-skewed due to long, llow tall of colder temperatures between 9 and 15 degree celcius
#While the crops are primarily grown in stable, warm climates, the data includes a few unusual records from cooler seasons or high-altitude regions

# %%
sns.boxplot(x="rainfall",data=df)
plt.title("Distribution of rainfall")
plt.show()

# %% [markdown]
# - The median value is 95mm - half the data points have rainfall below 95mm and the half have rainfall above it
# 
# - interquartile range is 50% of my data. It starts at 25th percentile (around 65mm) and ends at 75th percentile (around 125mm)
# 
# - The distribution is positively skewed. the low-to-moderate rainfall is the standard norm for the dataset

# %%
numeric_df = df.select_dtypes(include='number')

sns.heatmap(numeric_df.corr(), annot=True, cmap='coolwarm')

plt.title('Correlation Between Numerical Variables')
plt.show()

# %% [markdown]
# - The strongest connection: phosphorus and potassium (0.74)- This is a strong positive correlation between phosphorus and potassium,
# 
# - Nitrogen with P and K (-0.23 and -0.14) - nitrogen has a weak negative correlation with phosphorus and potassium
# 
# - Environment interplay: temperature and humidity (0.21) there is a weak-to-moderate positive correlation between temperature and humidity
# 
# - Independence: the ph and weather variables (0.00) soil ph shows virtually zero correlation with temperature (0.0018) and humidity (-0.0085)

# %%
df.groupby('label')['rainfall'].mean().sort_values().plot(
    kind='bar',
    figsize=(12, 6)
)

plt.title('Average Rainfall by Crop',fontsize=20)
plt.xlabel('Crop',fontsize=12)
plt.ylabel('Average Rainfall',fontsize=12)
plt.xticks(rotation=45)
plt.show()

# %% [markdown]
# ### Average conditions for each crop

# %%
# average value of each factor per crop, shown as a heatmap (colours = how far above or below the average crop)
profile = df.groupby('label')[['Nitrogen', 'phosphorus', 'potassium', 'temperature', 'humidity', 'ph', 'rainfall']].mean()
z = (profile - profile.mean()) / profile.std()
plt.figure(figsize=(10, 9))
sns.heatmap(z, annot=profile.round(1).astype(str), fmt='', cmap='vlag', center=0, linewidths=.5, cbar_kws={'label': 'standard deviations from the all-crop average'})
plt.title('Average growing conditions for each crop (numbers = mean values)')
plt.ylabel('')
plt.tight_layout()
plt.show()

# %% [markdown]
# - Each row is a crop; the colour shows whether the crop's average for that factor is above (red) or below (blue) the typical crop.
# - Read across a row to describe the conditions a crop prefers, and down a column to see which crops share a condition.

# %% [markdown]
# ## 4. Prepare the data

# %%
x = df.drop('label', axis=1)

y = df['label']

# %%
FEATURES = list(x.columns)
print(FEATURES)

# %%
x
#contains seven input features

# %%
#contains the 22 crop categories the model will learn to predict
y

# %%
#split data into training and testing
from sklearn.model_selection import train_test_split

# %%
x_train,x_test,y_train,y_test=train_test_split(
    x,y,
    test_size=0.2,
    random_state=42,
    stratify=y
)
#stratify=y - argument helps preserve the propositions of the crop categories in both sets

# %%
#check if the data is ready
print(x_train.shape)
print(x_test.shape)
print(y_train.shape)
print(y_test.shape)

# %%
#80% training data: 1760 records
#20% testing data: 440 records

# %% [markdown]
# ## 5. Train and test the models (Objective 3)

# %% [markdown]
# ### Decision Tree Model
# 
# a supervised ml algorithm that learns patterns from labelled data and uses them to make predictions

# %%
from sklearn.tree import DecisionTreeClassifier

# %%
dt_model=DecisionTreeClassifier(random_state=42)

# %%
dt_model.fit(x_train,y_train)

# %%
#make prediction
y_pred=dt_model.predict(x_test)

# %%
#first 10 predictions
y_pred[:10]

# %%
#evaluate the model's accuracy 
from sklearn.metrics import accuracy_score

# %%
dt_accuracy=accuracy_score(y_test,y_pred)
dt_accuracy*100

# %%
#the model correctly classified 97%  the test records 
#the decision tree correctly classified approximately 431 out of 440 test records

# %%
from sklearn.metrics import classification_report
print(classification_report(y_test,y_pred))

# %% [markdown]
# precision - out of the predictions made for a particular crop, how many were correct?
# recall - out of the actual records for a particular crop, how many did the model correctly identify?
# F1 - A balance between precision and recall

# %% [markdown]
# ### Confusion Matrix

# %%
from sklearn.metrics import confusion_matrix,ConfusionMatrixDisplay
import matplotlib.pyplot as plt

# %%
cm=confusion_matrix(y_test,y_pred,labels=dt_model.classes_)
disp=ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=dt_model.classes_
)

# %%
disp.plot(xticks_rotation=90)
plt.title("Decision Tree Confusion Matrix")
plt.show()

# %% [markdown]
# confusion matrix helps identify which crops the model predicts correctly and which crops it confuses with others

# %%
cm

# %%
from sklearn.metrics import classification_report
classification_report(y_test,y_pred)

# %% [markdown]
# - The decision tree classification model achieved an accuracy of approximately 97.95% on the testing dataset.
# 
# - The classification report showed an overall macro-average precision, recall and F1-score of 0.98.
# 
# - The model correctly classified most crop categories, with perfect classification performance observed for 16 crop categories. However, lower recall values were observed for blackgram (0.80), while lentil and mothbeans recorded F1-scores of 0.88 and 0.90 respectively. These results indicate that the Decision Tree model demonstrated strong classification performance, although some crop categories were occasionally misclassified.

# %% [markdown]
# ### RANDOM FOREST

# %%
from sklearn.ensemble import RandomForestClassifier

# %%
rf_model=RandomForestClassifier(
    n_estimators=100,
    random_state=42
)
#n_estimators=100 - the model will build 100 decision trees
#random_state=42 - makes the results reprodusible

# %%
rf_model.fit(x_train,y_train)

# %%
y_pred_rf=rf_model.predict(x_test)
#make predictions

# %%
#calculate accuracy
from sklearn.metrics import accuracy_score
rf_accuracy=accuracy_score(y_test,y_pred_rf)
rf_accuracy*100

# %% [markdown]
# - Random Forest correctly classified approximately 438 out of 440 test records

# %%
#examine Random Forest classification report
from sklearn.metrics import classification_report
classification_report(y_test,y_pred_rf)

# %%
#confusion matrix
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
cm_rf=confusion_matrix(y_test,y_pred_rf,labels=rf_model.classes_)

# %%
disp=ConfusionMatrixDisplay(
    confusion_matrix=cm_rf,
    display_labels=rf_model.classes_
)

# %%
disp.plot(xticks_rotation=90)
plt.title('Random Forest Confusion Matrix')
plt.show()

# %%
#updating the model comparison table
model_comparison=pd.DataFrame({
    'Model':['Decision Tree','Random Forest'],
    'Accuracy':[dt_accuracy,rf_accuracy]
})

# %%
model_comparison

# %%
#import all libraries
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.preprocessing import LabelEncoder

from sklearn.metrics import accuracy_score

# %% [markdown]
# ### Naive Bayes Classifier

# %%
#naive bayes calculates the probability that a particular observation belongs to a given crop category
#Gaussian Naive Bayes - used for continuous numerical features
nb_model=GaussianNB()

# %%
#train the model
nb_model.fit(x_train,y_train)

# %%
#make predictions
y_pred_nb=nb_model.predict(x_test)

# %%
nb_accuracy=accuracy_score(y_test,y_pred_nb)
nb_accuracy*100

# %% [markdown]
# ### Support Vector Machine (SVM)

# %%
#svm is a classification algorithm that identifies boundaries that separate different classes
svm_model=Pipeline([
    ('scaler',StandardScaler()),
    ('Classifier',SVC(kernel='rbf',random_state=42))
])

# %%
#Train the model
svm_model.fit(x_train,y_train)

# %%
#make prediction
y_pred_svm=svm_model.predict(x_test)

# %%
#evaluate accuracy
svm_accuracy=accuracy_score(y_test,y_pred_svm)
svm_accuracy*100

# %%
#StandardScaler() - standardizes the numerical features
#kernel='rbf' - allows svm to identify nonlinear classification boundaries
#random_state=42 - supports reproducibility

# %% [markdown]
# ### Logistic Regression

# %%
#logistic regression estimates the probability that an observation belongs and selects the most probable category
#create the model
lr_model=Pipeline([
    ('scaler',StandardScaler()),
    ('classifier',LogisticRegression(
        max_iter=2000,
        random_state=42
    ))
])

# %%
#train the model
lr_model.fit(x_train,y_train)

# %%
#make predictions
y_pred_lr=lr_model.predict(x_test)

# %%
#evaluate accuracy
lr_accuracy=accuracy_score(y_test,y_pred_lr)
lr_accuracy*100

# %% [markdown]
# ### XGBoost Classifier

# %%
#XGBoost (Extreme Gradient Boosting)
#it builds decision trees sequentially, with each new tree attempting to correct errors made by previous trees
#mostly used for structured/tabular datasets

# %%
#create model
le=LabelEncoder()
y_train_encoded=le.fit_transform(y_train)
y_test_encoded=le.transform(y_test)

# %%
#xgboost model
xgb_model=XGBClassifier(
    n_estimators=100,
    max_depth=6,
    learning_rate=0.1,
    objective='multi:softprob',
    eval_metric='mlogloss',
    random_state=42
)

# %%
#train the model
xgb_model.fit(x_train,y_train_encoded)
#we encode the labels because xgboost expects numerical class labels for this milticlass setup. label ecoding converts crop names into numerical representations while retaining their original meaning.

# %%
#make predictions
y_pred_xgb=xgb_model.predict(x_test)

# %%
#evaluate accuracy
xgb_accuracy=accuracy_score(y_test_encoded,y_pred_xgb)
xgb_accuracy*100

# %% [markdown]
# ### Compare All Models

# %%
model_comparison=pd.DataFrame({
    'Model':[
        'Decision Tree',
        'Naive Bayes',
        'SVM',
        'Logistic Regression',
        'Random Forest',
        'XGBoost'
    ],
    'Accuracy (%)':[
        dt_accuracy*100,
        nb_accuracy*100,
        svm_accuracy*100,
        lr_accuracy*100,
        rf_accuracy*100,
        xgb_accuracy*100
    ]
})

model_comparison.sort_values(
    by='Accuracy (%)',
    ascending=False
    )

# %% [markdown]
# ### visualize model performance

# %%
plt.figure(figsize=(10,6))
plt.bar(
    model_comparison['Model'],
    model_comparison['Accuracy (%)']
)
plt.title('Comparison of Crop Recommendation')
plt.xlabel('Machine Learning Models')
plt.ylabel('Accuracy (%)')
plt.xticks(rotation = 45)
plt.tight_layout()
plt.show()

# %% [markdown]
# ## 6. Which factors matter most? Random Forest feature importance (Objective 1)

# %%
importance = (pd.DataFrame({'Factor': FEATURES, 'Importance': rf_model.feature_importances_})
              .sort_values('Importance', ascending=False)
              .reset_index(drop=True))
importance['Share (%)'] = (importance['Importance'] * 100).round(1)
importance

# %%
plt.figure(figsize=(8, 4))
sns.barplot(data=importance, x='Share (%)', y='Factor', color='#1C6B63')
plt.title('Random Forest: share of importance by factor')
plt.xlabel('Share of total importance (%)')
plt.ylabel('')
plt.tight_layout()
plt.show()

# %%
# cross-check: permutation importance on the test set (how much accuracy drops when one factor is shuffled)
from sklearn.inspection import permutation_importance
perm = permutation_importance(rf_model, x_test, y_test, n_repeats=10, random_state=RANDOM_STATE, n_jobs=-1)
perm_table = (pd.DataFrame({'Factor': FEATURES,
                            'Accuracy drop when shuffled': perm.importances_mean,
                            'Std': perm.importances_std})
              .sort_values('Accuracy drop when shuffled', ascending=False)
              .reset_index(drop=True))
perm_table.round(4)

# %%
top3 = importance['Factor'].head(3).tolist()
print(f"The three most influential factors are {top3[0]}, {top3[1]} and {top3[2]}, "
      f"together {importance['Share (%)'].head(3).sum():.1f}% of the Random Forest's importance.")
print("Most influential by permutation:", perm_table['Factor'].iloc[0])

# %% [markdown]
# Use the ranking above to answer Objective 1 in the proposal. Impurity-based importance can favour factors with many distinct values, so the permutation table is the cross-check: if both rankings agree, the conclusion is safe to report.

# %% [markdown]
# ## 7. Test-set metrics for all six models (Objective 4)

# %%
from sklearn.metrics import precision_recall_fscore_support

predictions = {
    'Decision Tree': y_pred,
    'Naive Bayes': y_pred_nb,
    'SVM': y_pred_svm,
    'Logistic Regression': y_pred_lr,
    'Random Forest': y_pred_rf,
    'XGBoost': le.inverse_transform(y_pred_xgb),
}
rows = []
for name, pred in predictions.items():
    p, r, f, _ = precision_recall_fscore_support(y_test, pred, average='macro', zero_division=0)
    rows.append({'Model': name,
                 'Accuracy (%)': accuracy_score(y_test, pred) * 100,
                 'Precision (macro)': p,
                 'Recall (macro)': r,
                 'F1 (macro)': f,
                 f'Wrong predictions (of {len(y_test)})': int((np.asarray(y_test) != np.asarray(pred)).sum())})
test_table = pd.DataFrame(rows).sort_values('F1 (macro)', ascending=False).reset_index(drop=True)
test_table.round(4)

# %%
# which crops did the two leaders get wrong?
for name in ['Naive Bayes', 'Random Forest']:
    wrong = pd.Series(np.asarray(y_test)[np.asarray(y_test) != np.asarray(predictions[name])])
    print(name, '-> misclassified crops:', wrong.value_counts().to_dict())

# %% [markdown]
# ## 8. Breaking the Naive Bayes / Random Forest tie: cross-validation
# 
# On one 440-row test split, Naive Bayes and Random Forest score the same accuracy. One test row is only 0.23 percentage points, so a single split cannot separate them. Here every model is scored with **5-fold stratified cross-validation repeated 3 times** on the training set (15 scores per model). The test set is not touched.

# %%
from sklearn.model_selection import RepeatedStratifiedKFold, cross_validate

cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=RANDOM_STATE)
scoring = {'accuracy': 'accuracy', 'precision': 'precision_macro', 'recall': 'recall_macro', 'f1': 'f1_macro'}
models_cv = {
    'Decision Tree': dt_model,
    'Naive Bayes': nb_model,
    'SVM': svm_model,
    'Logistic Regression': lr_model,
    'Random Forest': rf_model,
    'XGBoost': xgb_model,
}
cv_scores = {}
for name, model in models_cv.items():
    # y_train_encoded (numbers) is used so XGBoost and the other models see identical labels
    cv_scores[name] = cross_validate(model, x_train, y_train_encoded, cv=cv, scoring=scoring, n_jobs=-1)
    print(name, 'done')

# %%
cv_table = pd.DataFrame({
    name: {
        'Accuracy mean (%)': res['test_accuracy'].mean() * 100,
        'Accuracy std (%)': res['test_accuracy'].std() * 100,
        'Precision (macro)': res['test_precision'].mean(),
        'Recall (macro)': res['test_recall'].mean(),
        'F1 mean (macro)': res['test_f1'].mean(),
        'F1 std': res['test_f1'].std(),
    } for name, res in cv_scores.items()
}).T.sort_values('F1 mean (macro)', ascending=False)
cv_table.round(4)

# %%
acc_folds = pd.DataFrame({name: res['test_accuracy'] * 100 for name, res in cv_scores.items()})[cv_table.index]
plt.figure(figsize=(9, 5))
sns.boxplot(data=acc_folds, orient='h', color='#8FB8B3')
plt.xlabel('Accuracy (%) across the 15 folds')
plt.title('Cross-validated accuracy by model')
plt.tight_layout()
plt.show()

# %%
# paired comparison: Random Forest against every other model, on the same 15 folds
from scipy import stats

def paired(a, b):
    xa, xb = cv_scores[a]['test_accuracy'], cv_scores[b]['test_accuracy']
    diff = xa - xb
    if diff.std() == 0:
        p = 1.0 if diff.mean() == 0 else 0.0
    else:
        p = stats.ttest_rel(xa, xb).pvalue
    return {'Compared with': b, 'Mean accuracy difference (points)': diff.mean() * 100, 'p-value (paired t-test)': p}

rf_vs = pd.DataFrame([paired('Random Forest', b) for b in cv_scores if b != 'Random Forest'])
rf_vs.round(4)

# %% [markdown]
# **How to read this.** A positive difference means Random Forest scored higher. A p-value below 0.05 suggests a real difference; above 0.05 means the two cannot be separated. Repeated cross-validation scores overlap, so treat the p-values as a guide, not proof.
# 
# **If Random Forest and Naive Bayes still cannot be separated,** prefer Random Forest for the dashboard: it does not assume the factors are independent (your own heatmap shows phosphorus and potassium are strongly correlated, which Naive Bayes ignores), and it gives the feature importances used for Objective 1.

# %%
FINAL_MODEL = 'Random Forest'   # change to another model name from cv_table if cross-validation points elsewhere
print('Top model by cross-validated macro-F1:', cv_table.index[0])
print('Model chosen for the dashboard      :', FINAL_MODEL)

# %% [markdown]
# ## 9. Final model: test result, retrain and save

# %%
from sklearn.base import clone
from sklearn.metrics import classification_report, ConfusionMatrixDisplay

deployable = {'Decision Tree': dt_model, 'Naive Bayes': nb_model, 'SVM': svm_model,
              'Logistic Regression': lr_model, 'Random Forest': rf_model}
assert FINAL_MODEL in deployable, 'Choose one of: ' + ', '.join(deployable)

# test-set result for the chosen model (trained on the 80% training split)
print(f'{FINAL_MODEL}: test-set report')
print(classification_report(y_test, predictions[FINAL_MODEL]))
ConfusionMatrixDisplay.from_predictions(y_test, predictions[FINAL_MODEL], xticks_rotation=90, colorbar=False)
plt.title(f'{FINAL_MODEL}: confusion matrix on the test set')
plt.tight_layout()
plt.show()

# %%
# the dashboard model uses the same settings, trained on all records
deploy_model = clone(deployable[FINAL_MODEL]).fit(x, y)

crop_ranges = {crop: {f: (float(g[f].quantile(0.05)), float(g[f].quantile(0.95))) for f in FEATURES}
               for crop, g in df.groupby('label')}
final_row = test_table.set_index('Model').loc[FINAL_MODEL]

artifacts = {
    'model': deploy_model,
    'model_name': FINAL_MODEL,
    'features': FEATURES,
    'classes': list(deploy_model.classes_),
    'feature_stats': df[FEATURES].describe().T[['min', '50%', 'max']],
    'crop_profile': df.groupby('label')[FEATURES].mean().round(2),
    'crop_ranges': crop_ranges,
    'test_table': test_table,
    'cv_table': cv_table,
    'importance': importance[['Factor', 'Share (%)']],
    'importance_source': 'Random Forest',
    'final_test_metrics': {'accuracy': float(final_row['Accuracy (%)']),
                           'precision': float(final_row['Precision (macro)']),
                           'recall': float(final_row['Recall (macro)']),
                           'f1': float(final_row['F1 (macro)'])},
    'n_records': int(len(df)), 'n_train': int(len(x_train)), 'n_test': int(len(x_test)),
}
joblib.dump(artifacts, MODEL_PATH)
print('Saved:', MODEL_PATH.resolve())

# %% [markdown]
# ## 10. Recommend a crop for one set of conditions

# %%
def recommend_crop(nitrogen, phosphorus, potassium, temperature, humidity, ph, rainfall, top_n=3):
    """Return the top_n crops with their probability (%) for one set of conditions."""
    values = {'Nitrogen': nitrogen, 'phosphorus': phosphorus, 'potassium': potassium,
              'temperature': temperature, 'humidity': humidity, 'ph': ph, 'rainfall': rainfall}
    row = pd.DataFrame([values])[FEATURES]
    probs = deploy_model.predict_proba(row)[0]
    best = np.argsort(probs)[::-1][:top_n]
    return [(deploy_model.classes_[i], round(float(probs[i]) * 100, 1)) for i in best]

# example: the first record of the dataset (a rice record)
recommend_crop(90, 42, 43, 20.88, 82.0, 6.5, 202.9)

# %% [markdown]
# ## 11. Show the recommendations in a dashboard
# 
# 1. Run all cells above so `crop_model.joblib` is created.
# 2. Keep `app.py`, `requirements.txt` and `crop_model.joblib` in one folder.
# 3. In a terminal: `pip install -r requirements.txt`, then `streamlit run app.py`.
# 
# **Limits to state in the proposal and report:** the models are trained on an open benchmark dataset with no location information and have not been validated on field data from the cooperative. The scores above describe this dataset, not guaranteed farm outcomes. Use the recommendations to support, not replace, an extension officer's advice.
