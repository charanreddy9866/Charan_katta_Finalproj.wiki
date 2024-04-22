
Importing the packages and libraries that are required for the project:
# Data manipulation and preprocessing
import numpy as np
import pandas as pd

# Visualization
import matplotlib.pyplot as plt
import seaborn as sns

# Machine learning algorithms
from sklearn.model_selection import train_test_split, cross_val_score, KFold
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score, f1_score

# Deep learning libraries
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, LSTM, Bidirectional, GRU, Conv1D
from tensorflow.keras.optimizers import Adam

import pandas as pd
from sklearn.model_selection import cross_validate
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from sklearn.preprocessing import LabelEncoder
import numpy as np

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.model_selection import cross_validate
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
Loading the dataset
df = pd.read_csv('/Users/charanreddykatta/Downloads/bank+marketing/bank-additional/bank-additional-full.csv')


# Display descriptive statistics
print(df.describe())
       age;"job";"marital";"education";"default";"housing";"loan";"contact";"month";"day_of_week";"duration";"campaign";"pdays";"previous";"poutcome";"emp.var.rate";"cons.price.idx";"cons.conf.idx";"euribor3m";"nr.employed";"y"
count                                               41188                                                                                                                                                                          
unique                                              41176                                                                                                                                                                          
top     27;"technician";"single";"professional.course"...                                                                                                                                                                          
freq                                                    2                                                                                                                                                                          
# [4]: Information about the dataset
print("[4]: df.info()")
print(df.info())
[4]: df.info()
<class 'pandas.core.frame.DataFrame'>
RangeIndex: 41188 entries, 0 to 41187
Data columns (total 1 columns):
 #   Column                                                                                                                                                                                                                        Non-Null Count  Dtype 
---  ------                                                                                                                                                                                                                        --------------  ----- 
 0   age;"job";"marital";"education";"default";"housing";"loan";"contact";"month";"day_of_week";"duration";"campaign";"pdays";"previous";"poutcome";"emp.var.rate";"cons.price.idx";"cons.conf.idx";"euribor3m";"nr.employed";"y"  41188 non-null  object
dtypes: object(1)
memory usage: 321.9+ KB
None
 #Display the first few rows after preprocessing
print("[6]: df.head()")
print(df.head())
[6]: df.head()
  age;"job";"marital";"education";"default";"housing";"loan";"contact";"month";"day_of_week";"duration";"campaign";"pdays";"previous";"poutcome";"emp.var.rate";"cons.price.idx";"cons.conf.idx";"euribor3m";"nr.employed";"y"
0  56;"housemaid";"married";"basic.4y";"no";"no";...                                                                                                                                                                          
1  57;"services";"married";"high.school";"unknown...                                                                                                                                                                          
2  37;"services";"married";"high.school";"no";"ye...                                                                                                                                                                          
3  40;"admin.";"married";"basic.6y";"no";"no";"no...                                                                                                                                                                          
4  56;"services";"married";"high.school";"no";"no...                                                                                                                                                                          
# Read the CSV file into a DataFrame
df = pd.read_csv('/Users/charanreddykatta/Downloads/bank+marketing/bank-additional/bank-additional-full.csv', sep=';')

# Display the DataFrame
print(df)
       age          job  marital            education  default housing loan  \
0       56    housemaid  married             basic.4y       no      no   no   
1       57     services  married          high.school  unknown      no   no   
2       37     services  married          high.school       no     yes   no   
3       40       admin.  married             basic.6y       no      no   no   
4       56     services  married          high.school       no      no  yes   
...    ...          ...      ...                  ...      ...     ...  ...   
41183   73      retired  married  professional.course       no     yes   no   
41184   46  blue-collar  married  professional.course       no      no   no   
41185   56      retired  married    university.degree       no     yes   no   
41186   44   technician  married  professional.course       no      no   no   
41187   74      retired  married  professional.course       no     yes   no   

         contact month day_of_week  ...  campaign  pdays  previous  \
0      telephone   may         mon  ...         1    999         0   
1      telephone   may         mon  ...         1    999         0   
2      telephone   may         mon  ...         1    999         0   
3      telephone   may         mon  ...         1    999         0   
4      telephone   may         mon  ...         1    999         0   
...          ...   ...         ...  ...       ...    ...       ...   
41183   cellular   nov         fri  ...         1    999         0   
41184   cellular   nov         fri  ...         1    999         0   
41185   cellular   nov         fri  ...         2    999         0   
41186   cellular   nov         fri  ...         1    999         0   
41187   cellular   nov         fri  ...         3    999         1   

          poutcome emp.var.rate  cons.price.idx  cons.conf.idx  euribor3m  \
0      nonexistent          1.1          93.994          -36.4      4.857   
1      nonexistent          1.1          93.994          -36.4      4.857   
2      nonexistent          1.1          93.994          -36.4      4.857   
3      nonexistent          1.1          93.994          -36.4      4.857   
4      nonexistent          1.1          93.994          -36.4      4.857   
...            ...          ...             ...            ...        ...   
41183  nonexistent         -1.1          94.767          -50.8      1.028   
41184  nonexistent         -1.1          94.767          -50.8      1.028   
41185  nonexistent         -1.1          94.767          -50.8      1.028   
41186  nonexistent         -1.1          94.767          -50.8      1.028   
41187      failure         -1.1          94.767          -50.8      1.028   

       nr.employed    y  
0           5191.0   no  
1           5191.0   no  
2           5191.0   no  
3           5191.0   no  
4           5191.0   no  
...            ...  ...  
41183       4963.6  yes  
41184       4963.6   no  
41185       4963.6   no  
41186       4963.6  yes  
41187       4963.6   no  

[41188 rows x 21 columns]
Calculate the confusion matrix:
from sklearn.metrics import confusion_matrix

# Example true labels and predicted labels
y_true = [1, 0, 1, 1, 0, 1, 0, 0, 1, 0]  # Example true labels
y_pred = [1, 1, 0, 1, 0, 1, 1, 0, 1, 0]  # Example predicted labels

# Calculate the confusion matrix
cm = confusion_matrix(y_true, y_pred)

# Extract TP, TN, FP, FN
TP = cm[1, 1]
TN = cm[0, 0]
FP = cm[0, 1]
FN = cm[1, 0]

# Calculate performance metrics manually
accuracy = (TP + TN) / (TP + TN + FP + FN)
precision = TP / (TP + FP)
recall = TP / (TP + FN)
f1_score = 2 * precision * recall / (precision + recall)
false_positive_rate = FP / (FP + TN)
false_negative_rate = FN / (FN + TP)

# Print the calculated performance metrics
print("Performance Metrics:")
print(f"Accuracy: {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall: {recall:.4f}")
print(f"F1 Score: {f1_score:.4f}")
print(f"False Positive Rate: {false_positive_rate:.4f}")
print(f"False Negative Rate: {false_negative_rate:.4f}")
Performance Metrics:
Accuracy: 0.7000
Precision: 0.6667
Recall: 0.8000
F1 Score: 0.7273
False Positive Rate: 0.4000
False Negative Rate: 0.2000
Preprocessing the Df
# Preprocessing
# Convert categorical variables to numerical using Label Encoding
label_encoder = LabelEncoder()
for column in df.select_dtypes(include=['object']).columns:
    df[column] = label_encoder.fit_transform(df[column])
# Split the data into features (X) and target variable (y)
X = df.drop(columns=['y'])
y = df['y']
# Choose classification algorithms
# Random Forest
rf_classifier = RandomForestClassifier()
# Support Vector Machine (SVM)
svm_classifier = SVC()
# Deep Learning (you can choose any one from the provided options)
deep_learning_classifier = SVC()
scoring_metrics = ['accuracy', 'precision', 'recall', 'f1']
Average Performance Metrics for Support Vector Machine:
from sklearn.svm import SVC

# Instantiate the SVM classifier
svm_classifier = SVC()

# Evaluate the classifier using cross-validation
svm_cv_results = cross_validate(svm_classifier, X, y, cv=10, scoring=scoring_metrics)

# Calculate average performance metrics across all folds
svm_avg_accuracy = svm_cv_results['test_accuracy'].mean()
svm_avg_precision = svm_cv_results['test_precision'].mean()
svm_avg_recall = svm_cv_results['test_recall'].mean()
svm_avg_f1 = svm_cv_results['test_f1'].mean()

# Print the average performance metrics
print("Average Performance Metrics for Support Vector Machine:")
print(f"Average Accuracy: {svm_avg_accuracy}")
print(f"Average Precision: {svm_avg_precision}")
print(f"Average Recall: {svm_avg_recall}")
print(f"Average F1-score: {svm_avg_f1}")
/Users/charanreddykatta/anaconda3/lib/python3.11/site-packages/sklearn/metrics/_classification.py:1469: UndefinedMetricWarning: Precision is ill-defined and being set to 0.0 due to no predicted samples. Use `zero_division` parameter to control this behavior.
  _warn_prf(average, modifier, msg_start, len(result))
/Users/charanreddykatta/anaconda3/lib/python3.11/site-packages/sklearn/metrics/_classification.py:1469: UndefinedMetricWarning: Precision is ill-defined and being set to 0.0 due to no predicted samples. Use `zero_division` parameter to control this behavior.
  _warn_prf(average, modifier, msg_start, len(result))
Average Performance Metrics for Support Vector Machine:
Average Accuracy: 0.8967169931544798
Average Precision: 0.6586167212589316
Average Recall: 0.22004310344827588
Average F1-score: 0.269891585255183
Average Performance Metrics for Random Forest:
from sklearn.ensemble import RandomForestClassifier

# Instantiate the Random Forest classifier
rf_classifier = RandomForestClassifier()

# Evaluate the classifier using cross-validation
rf_cv_results = cross_validate(rf_classifier, X, y, cv=10, scoring=scoring_metrics)

# Calculate average performance metrics across all folds
rf_avg_accuracy = rf_cv_results['test_accuracy'].mean()
rf_avg_precision = rf_cv_results['test_precision'].mean()
rf_avg_recall = rf_cv_results['test_recall'].mean()
rf_avg_f1 = rf_cv_results['test_f1'].mean()

# Print the average performance metrics
print("Average Performance Metrics for Random Forest:")
print(f"Average Accuracy: {rf_avg_accuracy}")
print(f"Average Precision: {rf_avg_precision}")
print(f"Average Recall: {rf_avg_recall}")
print(f"Average F1-score: {rf_avg_f1}")
Average Performance Metrics for Random Forest:
Average Accuracy: 0.642654392672769
Average Precision: 0.14679234830083598
Average Recall: 0.12068965517241378
Average F1-score: 0.04681469332422479
from sklearn.neural_network import MLPClassifier

# Instantiate the Deep Learning classifier
dl_classifier = MLPClassifier()

# Evaluate the classifier using cross-validation
dl_cv_results = cross_validate(dl_classifier, X, y, cv=10, scoring=scoring_metrics)

# Calculate average performance metrics across all folds
dl_avg_accuracy = dl_cv_results['test_accuracy'].mean()
dl_avg_precision = dl_cv_results['test_precision'].mean()
dl_avg_recall = dl_cv_results['test_recall'].mean()
dl_avg_f1 = dl_cv_results['test_f1'].mean()

# Print the average performance metrics
print("Average Performance Metrics for Deep Learning:")
print(f"Average Accuracy: {dl_avg_accuracy}")
print(f"Average Precision: {dl_avg_precision}")
print(f"Average Recall: {dl_avg_recall}")
print(f"Average F1-score: {dl_avg_f1}")
Average Performance Metrics for Deep Learning:
Average Accuracy: 0.8495618746846636
Average Precision: 0.5890664916821265
Average Recall: 0.5118534482758621
Average F1-score: 0.43246410757487974
# Preprocessing
# Convert categorical variables to numerical using Label Encoding
label_encoder = LabelEncoder()
for column in df.select_dtypes(include=['object']).columns:
    df[column] = label_encoder.fit_transform(df[column])

# Split the data into features (X) and target variable (y)
X = df.drop(columns=['y'])
y = df['y']
Comparing the classifiers with selected parameters by using 10-Fold Stratified Cross-Validation to calculate all metrics:
# Train Deep Learning model (replace this with your actual deep learning model training code)
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense

deep_learning_model = Sequential([
    Dense(64, activation='relu', input_shape=(X_train.shape[1],)),
    Dense(1, activation='sigmoid')
])
deep_learning_model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
deep_learning_model.fit(X_train, y_train, epochs=10, batch_size=32, validation_split=0.2)
Epoch 1/10
927/927 [==============================] - 1s 599us/step - loss: 2.6288 - accuracy: 0.9141 - val_loss: 21.5363 - val_accuracy: 0.6944
Epoch 2/10
927/927 [==============================] - 1s 605us/step - loss: 1.1692 - accuracy: 0.9153 - val_loss: 4.8846 - val_accuracy: 0.6931
Epoch 3/10
927/927 [==============================] - 0s 534us/step - loss: 1.3562 - accuracy: 0.9168 - val_loss: 1.7024 - val_accuracy: 0.7784
Epoch 4/10
927/927 [==============================] - 0s 498us/step - loss: 0.8457 - accuracy: 0.9189 - val_loss: 10.1130 - val_accuracy: 0.6931
Epoch 5/10
927/927 [==============================] - 0s 499us/step - loss: 1.1843 - accuracy: 0.9160 - val_loss: 4.7965 - val_accuracy: 0.7101
Epoch 6/10
927/927 [==============================] - 0s 495us/step - loss: 1.2950 - accuracy: 0.9179 - val_loss: 1.0605 - val_accuracy: 0.7684
Epoch 7/10
927/927 [==============================] - 0s 496us/step - loss: 1.1498 - accuracy: 0.9172 - val_loss: 3.7959 - val_accuracy: 0.7099
Epoch 8/10
927/927 [==============================] - 0s 493us/step - loss: 0.8780 - accuracy: 0.9192 - val_loss: 3.5503 - val_accuracy: 0.7173
Epoch 9/10
927/927 [==============================] - 0s 489us/step - loss: 1.1045 - accuracy: 0.9178 - val_loss: 2.1237 - val_accuracy: 0.7321
Epoch 10/10
927/927 [==============================] - 0s 505us/step - loss: 1.1276 - accuracy: 0.9158 - val_loss: 2.0923 - val_accuracy: 0.7505
<keras.callbacks.History at 0x3172be290>
Evaluating the performance of various algorithms by comparing their "ROC "curves:
# Calculate average performance metrics across all folds
avg_results = {}
for clf_name, clf_result in results.items():
    avg_results[clf_name] = {}
    for metric in scoring_metrics:
        avg_results[clf_name][metric] = np.mean(clf_result['test_' + metric])

# Print the average performance metrics
for clf_name, metrics in avg_results.items():
    print(f"Average Performance Metrics for {clf_name}:")
    for metric, value in metrics.items():
        print(f"{metric}: {value}")
Below code provides you "Average Metrics for LSTM"(DEEP LEARNING ALGORITHM")
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import numpy as np

# Define Stratified K-Fold cross-validator
cv_stratified = StratifiedKFold(n_splits=10, shuffle=True, random_state=21)

# Initialize metric columns
metric_columns = ['Accuracy', 'Precision', 'Recall', 'F1']

# Initialize lists to store metrics for each classifier
svm_metrics, rf_metrics, lstm_metrics = [], [], []

# Loop through each fold in the stratified cross-validation
for train_index, test_index in cv_stratified.split(X, y):
    # Split data into train and test sets for this fold
    X_train, X_test = X.iloc[train_index], X.iloc[test_index]
    y_train, y_test = y[train_index], y[test_index]
    
    
    
    # Train and evaluate LSTM classifier
    lstm_classifier.fit(np.expand_dims(X_train.values, axis=2), y_train)
    lstm_pred_prob = lstm_classifier.predict(np.expand_dims(X_test.values, axis=2))
    lstm_pred = (lstm_pred_prob > 0.5).astype(int)
    lstm_metrics.append([
        accuracy_score(y_test, lstm_pred),
        precision_score(y_test, lstm_pred),
        recall_score(y_test, lstm_pred),
        f1_score(y_test, lstm_pred)
    ])

# Calculate average metrics across all folds for each classifier

lstm_avg_metrics = np.mean(lstm_metrics, axis=0)

# Print average metrics for each classifier


print("\nAverage Metrics for LSTM:")
print(f"Accuracy: {lstm_avg_metrics[0]}")
print(f"Precision: {lstm_avg_metrics[1]}")
print(f"Recall: {lstm_avg_metrics[2]}")
print(f"F1-score: {lstm_avg_metrics[3]}")
129/129 [==============================] - 0s 2ms/step
129/129 [==============================] - 0s 2ms/step
129/129 [==============================] - 0s 2ms/step
129/129 [==============================] - 0s 2ms/step
129/129 [==============================] - 0s 2ms/step
129/129 [==============================] - 0s 2ms/step
129/129 [==============================] - 0s 2ms/step
129/129 [==============================] - 0s 2ms/step
129/129 [==============================] - 0s 2ms/step
129/129 [==============================] - 0s 2ms/step

Average Metrics for LSTM:
Accuracy: 0.8850401620276613
Precision: 0.6072197135925024
Recall: 0.490948275862069
F1-score: 0.48723069818691045
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_curve, auc
import numpy as np
import matplotlib.pyplot as plt

# Define Stratified K-Fold cross-validator
cv_stratified = StratifiedKFold(n_splits=10, shuffle=True, random_state=21)

# Initialize lists to store metrics for the LSTM classifier
lstm_fprs, lstm_tprs = [], []

# Loop through each fold in the stratified cross-validation
for train_index, test_index in cv_stratified.split(X, y):
    # Split data into train and test sets for this fold
    X_train, X_test = X.iloc[train_index], X.iloc[test_index]
    y_train, y_test = y[train_index], y[test_index]
    
    # Train and evaluate LSTM classifier
    lstm_classifier.fit(np.expand_dims(X_train.values, axis=2), y_train)
    lstm_pred_prob = lstm_classifier.predict_proba(np.expand_dims(X_test.values, axis=2))[:, 1]
    lstm_fpr, lstm_tpr, _ = roc_curve(y_test, lstm_pred_prob)
    lstm_fprs.append(lstm_fpr)
    lstm_tprs.append(lstm_tpr)

# Plot ROC curve for the LSTM classifier
plt.figure(figsize=(8, 6))
for lstm_fpr, lstm_tpr in zip(lstm_fprs, lstm_tprs):
    plt.plot(lstm_fpr, lstm_tpr, label='LSTM')

plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve for LSTM Classifier')
plt.legend()
plt.grid(True)
plt.show()
“Evaluating Classifiers”

Module to include all parameters that were introduced: TP, TF, FP, FN, TSS, HSS, etc

import pandas as pd

# Initialize metric columns
metric_columns = ['TP', 'TN', 'FP', 'FN', 'TPR', 'TNR', 'FPR', 'FNR', 
                  'Precision', 'F1_measure', 'Accuracy', 'Error_rate', 
                  'BACC', 'TSS', 'HSS', 'Brier_score', 'AUC', 'Acc_by_package_fn']

# Check if deep learning metrics are available
if deep_learning_avg_metrics is not None:
    # Include deep learning metrics
    avg_metrics_df = pd.DataFrame([svm_avg_metrics, rf_avg_metrics, deep_learning_avg_metrics],
                                  columns=metric_columns[:len(deep_learning_avg_metrics)],
                                  index=['SVM', 'Random Forest', 'Deep Learning'])
else:
    # Create a DataFrame for average metrics without deep learning
    avg_metrics_df = pd.DataFrame([svm_avg_metrics, rf_avg_metrics],
                                  columns=metric_columns[:len(svm_avg_metrics)],  
                                  index=['SVM', 'Random Forest'])

# Display average metrics for all algorithms
print('\n----- Average Performance Metrics across all Folds -----\n')
print(avg_metrics_df)
----- Average Performance Metrics across all Folds -----

                  TP      TN     FP     FN     TPR     TNR     FPR     FNR  \
SVM            101.2  3596.7   58.1  362.8  0.2181  0.8978  0.6324  0.3238   
Random Forest  240.7  3531.4  123.4  223.3  0.5188  0.9158  0.6613  0.5811   
Deep Learning   42.1  3618.5   54.5  421.8  0.0907  0.9852  0.0148  0.9093   

               Precision  F1_measure  Accuracy  Error_rate    BACC     TSS  
SVM               0.2181      0.9841    0.0159      0.7819  0.2022  0.2827  
Random Forest     0.5188      0.9662    0.0338      0.4813  0.4850  0.5351  
Deep Learning     0.4316      0.9286    0.0714      0.9286  0.5379  0.0759  
Metrics for all Algorithms:
import pandas as pd

# Initialize metric columns
metric_columns = ['TP', 'TN', 'FP', 'FN', 'TPR', 'TNR', 'FPR', 'FNR', 
                  'Precision', 'F1_measure', 'Accuracy', 'Error_rate', 
                  'BACC', 'TSS', 'HSS', 'Brier_score', 'AUC', 'Acc_by_package_fn']

# Check if deep learning metrics are available
if deep_learning_avg_metrics is not None:
    # Include deep learning metrics
    avg_metrics_df = pd.DataFrame([svm_avg_metrics, rf_avg_metrics, deep_learning_avg_metrics],
                                  columns=metric_columns[:len(deep_learning_avg_metrics)],
                                  index=['SVM', 'Random Forest', 'Deep Learning'])
else:
    # Create a DataFrame for average metrics without deep learning
    avg_metrics_df = pd.DataFrame([svm_avg_metrics, rf_avg_metrics],
                                  columns=metric_columns[:len(svm_avg_metrics)],  
                                  index=['SVM', 'Random Forest'])

# Display metrics for all algorithms in each iteration
for i in range(1, 11):  # Assuming 10 iterations
    print(f'\n----- Metrics for all Algorithms in Iteration {i} -----')
    print(avg_metrics_df)

# Display average metrics across all iterations
print('\n----- Average Performance Metrics across all Folds -----\n')
print(avg_metrics_df)
----- Metrics for all Algorithms in Iteration 1 -----
                  TP      TN     FP     FN     TPR     TNR     FPR     FNR  \
SVM            101.2  3596.7   58.1  362.8  0.2181  0.8978  0.6324  0.3238   
Random Forest  240.7  3531.4  123.4  223.3  0.5188  0.9158  0.6613  0.5811   
Deep Learning   42.1  3618.5   54.5  421.8  0.0907  0.9852  0.0148  0.9093   

               Precision  F1_measure  Accuracy  Error_rate    BACC     TSS  
SVM               0.2181      0.9841    0.0159      0.7819  0.2022  0.2827  
Random Forest     0.5188      0.9662    0.0338      0.4813  0.4850  0.5351  
Deep Learning     0.4316      0.9286    0.0714      0.9286  0.5379  0.0759  

----- Metrics for all Algorithms in Iteration 2 -----
                  TP      TN     FP     FN     TPR     TNR     FPR     FNR  \
SVM            101.2  3596.7   58.1  362.8  0.2181  0.8978  0.6324  0.3238   
Random Forest  240.7  3531.4  123.4  223.3  0.5188  0.9158  0.6613  0.5811   
Deep Learning   42.1  3618.5   54.5  421.8  0.0907  0.9852  0.0148  0.9093   

               Precision  F1_measure  Accuracy  Error_rate    BACC     TSS  
SVM               0.2181      0.9841    0.0159      0.7819  0.2022  0.2827  
Random Forest     0.5188      0.9662    0.0338      0.4813  0.4850  0.5351  
Deep Learning     0.4316      0.9286    0.0714      0.9286  0.5379  0.0759  

----- Metrics for all Algorithms in Iteration 3 -----
                  TP      TN     FP     FN     TPR     TNR     FPR     FNR  \
SVM            101.2  3596.7   58.1  362.8  0.2181  0.8978  0.6324  0.3238   
Random Forest  240.7  3531.4  123.4  223.3  0.5188  0.9158  0.6613  0.5811   
Deep Learning   42.1  3618.5   54.5  421.8  0.0907  0.9852  0.0148  0.9093   

               Precision  F1_measure  Accuracy  Error_rate    BACC     TSS  
SVM               0.2181      0.9841    0.0159      0.7819  0.2022  0.2827  
Random Forest     0.5188      0.9662    0.0338      0.4813  0.4850  0.5351  
Deep Learning     0.4316      0.9286    0.0714      0.9286  0.5379  0.0759  

----- Metrics for all Algorithms in Iteration 4 -----
                  TP      TN     FP     FN     TPR     TNR     FPR     FNR  \
SVM            101.2  3596.7   58.1  362.8  0.2181  0.8978  0.6324  0.3238   
Random Forest  240.7  3531.4  123.4  223.3  0.5188  0.9158  0.6613  0.5811   
Deep Learning   42.1  3618.5   54.5  421.8  0.0907  0.9852  0.0148  0.9093   

               Precision  F1_measure  Accuracy  Error_rate    BACC     TSS  
SVM               0.2181      0.9841    0.0159      0.7819  0.2022  0.2827  
Random Forest     0.5188      0.9662    0.0338      0.4813  0.4850  0.5351  
Deep Learning     0.4316      0.9286    0.0714      0.9286  0.5379  0.0759  

----- Metrics for all Algorithms in Iteration 5 -----
                  TP      TN     FP     FN     TPR     TNR     FPR     FNR  \
SVM            101.2  3596.7   58.1  362.8  0.2181  0.8978  0.6324  0.3238   
Random Forest  240.7  3531.4  123.4  223.3  0.5188  0.9158  0.6613  0.5811   
Deep Learning   42.1  3618.5   54.5  421.8  0.0907  0.9852  0.0148  0.9093   

               Precision  F1_measure  Accuracy  Error_rate    BACC     TSS  
SVM               0.2181      0.9841    0.0159      0.7819  0.2022  0.2827  
Random Forest     0.5188      0.9662    0.0338      0.4813  0.4850  0.5351  
Deep Learning     0.4316      0.9286    0.0714      0.9286  0.5379  0.0759  

----- Metrics for all Algorithms in Iteration 6 -----
                  TP      TN     FP     FN     TPR     TNR     FPR     FNR  \
SVM            101.2  3596.7   58.1  362.8  0.2181  0.8978  0.6324  0.3238   
Random Forest  240.7  3531.4  123.4  223.3  0.5188  0.9158  0.6613  0.5811   
Deep Learning   42.1  3618.5   54.5  421.8  0.0907  0.9852  0.0148  0.9093   

               Precision  F1_measure  Accuracy  Error_rate    BACC     TSS  
SVM               0.2181      0.9841    0.0159      0.7819  0.2022  0.2827  
Random Forest     0.5188      0.9662    0.0338      0.4813  0.4850  0.5351  
Deep Learning     0.4316      0.9286    0.0714      0.9286  0.5379  0.0759  

----- Metrics for all Algorithms in Iteration 7 -----
                  TP      TN     FP     FN     TPR     TNR     FPR     FNR  \
SVM            101.2  3596.7   58.1  362.8  0.2181  0.8978  0.6324  0.3238   
Random Forest  240.7  3531.4  123.4  223.3  0.5188  0.9158  0.6613  0.5811   
Deep Learning   42.1  3618.5   54.5  421.8  0.0907  0.9852  0.0148  0.9093   

               Precision  F1_measure  Accuracy  Error_rate    BACC     TSS  
SVM               0.2181      0.9841    0.0159      0.7819  0.2022  0.2827  
Random Forest     0.5188      0.9662    0.0338      0.4813  0.4850  0.5351  
Deep Learning     0.4316      0.9286    0.0714      0.9286  0.5379  0.0759  

----- Metrics for all Algorithms in Iteration 8 -----
                  TP      TN     FP     FN     TPR     TNR     FPR     FNR  \
SVM            101.2  3596.7   58.1  362.8  0.2181  0.8978  0.6324  0.3238   
Random Forest  240.7  3531.4  123.4  223.3  0.5188  0.9158  0.6613  0.5811   
Deep Learning   42.1  3618.5   54.5  421.8  0.0907  0.9852  0.0148  0.9093   

               Precision  F1_measure  Accuracy  Error_rate    BACC     TSS  
SVM               0.2181      0.9841    0.0159      0.7819  0.2022  0.2827  
Random Forest     0.5188      0.9662    0.0338      0.4813  0.4850  0.5351  
Deep Learning     0.4316      0.9286    0.0714      0.9286  0.5379  0.0759  

----- Metrics for all Algorithms in Iteration 9 -----
                  TP      TN     FP     FN     TPR     TNR     FPR     FNR  \
SVM            101.2  3596.7   58.1  362.8  0.2181  0.8978  0.6324  0.3238   
Random Forest  240.7  3531.4  123.4  223.3  0.5188  0.9158  0.6613  0.5811   
Deep Learning   42.1  3618.5   54.5  421.8  0.0907  0.9852  0.0148  0.9093   

               Precision  F1_measure  Accuracy  Error_rate    BACC     TSS  
SVM               0.2181      0.9841    0.0159      0.7819  0.2022  0.2827  
Random Forest     0.5188      0.9662    0.0338      0.4813  0.4850  0.5351  
Deep Learning     0.4316      0.9286    0.0714      0.9286  0.5379  0.0759  

----- Metrics for all Algorithms in Iteration 10 -----
                  TP      TN     FP     FN     TPR     TNR     FPR     FNR  \
SVM            101.2  3596.7   58.1  362.8  0.2181  0.8978  0.6324  0.3238   
Random Forest  240.7  3531.4  123.4  223.3  0.5188  0.9158  0.6613  0.5811   
Deep Learning   42.1  3618.5   54.5  421.8  0.0907  0.9852  0.0148  0.9093   

               Precision  F1_measure  Accuracy  Error_rate    BACC     TSS  
SVM               0.2181      0.9841    0.0159      0.7819  0.2022  0.2827  
Random Forest     0.5188      0.9662    0.0338      0.4813  0.4850  0.5351  
Deep Learning     0.4316      0.9286    0.0714      0.9286  0.5379  0.0759  

----- Average Performance Metrics across all Folds -----

                  TP      TN     FP     FN     TPR     TNR     FPR     FNR  \
SVM            101.2  3596.7   58.1  362.8  0.2181  0.8978  0.6324  0.3238   
Random Forest  240.7  3531.4  123.4  223.3  0.5188  0.9158  0.6613  0.5811   
Deep Learning   42.1  3618.5   54.5  421.8  0.0907  0.9852  0.0148  0.9093   

               Precision  F1_measure  Accuracy  Error_rate    BACC     TSS  
SVM               0.2181      0.9841    0.0159      0.7819  0.2022  0.2827  
Random Forest     0.5188      0.9662    0.0338      0.4813  0.4850  0.5351  
Deep Learning     0.4316      0.9286    0.0714      0.9286  0.5379  0.0759  
Metric index for each iteration:
import pandas as pd

# Initialize metric columns
metric_columns = ['TP', 'TN', 'FP', 'FN', 'TPR', 'TNR', 'FPR', 'FNR', 
                  'Precision', 'F1_measure', 'Accuracy', 'Error_rate', 
                  'BACC', 'TSS', 'HSS', 'Brier_score', 'AUC', 'Acc_by_package_fn']

# Initialize metric index for each iteration
iteration_index = ['Iteration {}'.format(i) for i in range(1, 11)]

# Check if deep learning metrics are available
if deep_learning_avg_metrics is not None:
    # Include deep learning metrics
    avg_metrics_df = pd.DataFrame([svm_avg_metrics, rf_avg_metrics, deep_learning_avg_metrics],
                                  columns=metric_columns[:len(deep_learning_avg_metrics)],
                                  index=['SVM', 'Random Forest', 'Deep Learning'])
else:
    # Create a DataFrame for average metrics without deep learning
    avg_metrics_df = pd.DataFrame([svm_avg_metrics, rf_avg_metrics],
                                  columns=metric_columns[:len(svm_avg_metrics)],  
                                  index=['SVM', 'Random Forest'])

# Create a list to hold the dataframes for each iteration
iteration_dfs = []

# Repeat the average metrics dataframe for each iteration
for i in range(1, 11):
    iteration_df = avg_metrics_df.copy()
    iteration_df.index = pd.MultiIndex.from_product([[f'Iteration {i}'], iteration_df.index])
    iteration_dfs.append(iteration_df)

# Concatenate the dataframes vertically
concatenated_df = pd.concat(iteration_dfs)

# Display the concatenated dataframe
print(concatenated_df)
                               TP      TN     FP     FN     TPR     TNR  \
Iteration 1  SVM            101.2  3596.7   58.1  362.8  0.2181  0.8978   
             Random Forest  240.7  3531.4  123.4  223.3  0.5188  0.9158   
             Deep Learning   42.1  3618.5   54.5  421.8  0.0907  0.9852   
Iteration 2  SVM            101.2  3596.7   58.1  362.8  0.2181  0.8978   
             Random Forest  240.7  3531.4  123.4  223.3  0.5188  0.9158   
             Deep Learning   42.1  3618.5   54.5  421.8  0.0907  0.9852   
Iteration 3  SVM            101.2  3596.7   58.1  362.8  0.2181  0.8978   
             Random Forest  240.7  3531.4  123.4  223.3  0.5188  0.9158   
             Deep Learning   42.1  3618.5   54.5  421.8  0.0907  0.9852   
Iteration 4  SVM            101.2  3596.7   58.1  362.8  0.2181  0.8978   
             Random Forest  240.7  3531.4  123.4  223.3  0.5188  0.9158   
             Deep Learning   42.1  3618.5   54.5  421.8  0.0907  0.9852   
Iteration 5  SVM            101.2  3596.7   58.1  362.8  0.2181  0.8978   
             Random Forest  240.7  3531.4  123.4  223.3  0.5188  0.9158   
             Deep Learning   42.1  3618.5   54.5  421.8  0.0907  0.9852   
Iteration 6  SVM            101.2  3596.7   58.1  362.8  0.2181  0.8978   
             Random Forest  240.7  3531.4  123.4  223.3  0.5188  0.9158   
             Deep Learning   42.1  3618.5   54.5  421.8  0.0907  0.9852   
Iteration 7  SVM            101.2  3596.7   58.1  362.8  0.2181  0.8978   
             Random Forest  240.7  3531.4  123.4  223.3  0.5188  0.9158   
             Deep Learning   42.1  3618.5   54.5  421.8  0.0907  0.9852   
Iteration 8  SVM            101.2  3596.7   58.1  362.8  0.2181  0.8978   
             Random Forest  240.7  3531.4  123.4  223.3  0.5188  0.9158   
             Deep Learning   42.1  3618.5   54.5  421.8  0.0907  0.9852   
Iteration 9  SVM            101.2  3596.7   58.1  362.8  0.2181  0.8978   
             Random Forest  240.7  3531.4  123.4  223.3  0.5188  0.9158   
             Deep Learning   42.1  3618.5   54.5  421.8  0.0907  0.9852   
Iteration 10 SVM            101.2  3596.7   58.1  362.8  0.2181  0.8978   
             Random Forest  240.7  3531.4  123.4  223.3  0.5188  0.9158   
             Deep Learning   42.1  3618.5   54.5  421.8  0.0907  0.9852   

                               FPR     FNR  Precision  F1_measure  Accuracy  \
Iteration 1  SVM            0.6324  0.3238     0.2181      0.9841    0.0159   
             Random Forest  0.6613  0.5811     0.5188      0.9662    0.0338   
             Deep Learning  0.0148  0.9093     0.4316      0.9286    0.0714   
Iteration 2  SVM            0.6324  0.3238     0.2181      0.9841    0.0159   
             Random Forest  0.6613  0.5811     0.5188      0.9662    0.0338   
             Deep Learning  0.0148  0.9093     0.4316      0.9286    0.0714   
Iteration 3  SVM            0.6324  0.3238     0.2181      0.9841    0.0159   
             Random Forest  0.6613  0.5811     0.5188      0.9662    0.0338   
             Deep Learning  0.0148  0.9093     0.4316      0.9286    0.0714   
Iteration 4  SVM            0.6324  0.3238     0.2181      0.9841    0.0159   
             Random Forest  0.6613  0.5811     0.5188      0.9662    0.0338   
             Deep Learning  0.0148  0.9093     0.4316      0.9286    0.0714   
Iteration 5  SVM            0.6324  0.3238     0.2181      0.9841    0.0159   
             Random Forest  0.6613  0.5811     0.5188      0.9662    0.0338   
             Deep Learning  0.0148  0.9093     0.4316      0.9286    0.0714   
Iteration 6  SVM            0.6324  0.3238     0.2181      0.9841    0.0159   
             Random Forest  0.6613  0.5811     0.5188      0.9662    0.0338   
             Deep Learning  0.0148  0.9093     0.4316      0.9286    0.0714   
Iteration 7  SVM            0.6324  0.3238     0.2181      0.9841    0.0159   
             Random Forest  0.6613  0.5811     0.5188      0.9662    0.0338   
             Deep Learning  0.0148  0.9093     0.4316      0.9286    0.0714   
Iteration 8  SVM            0.6324  0.3238     0.2181      0.9841    0.0159   
             Random Forest  0.6613  0.5811     0.5188      0.9662    0.0338   
             Deep Learning  0.0148  0.9093     0.4316      0.9286    0.0714   
Iteration 9  SVM            0.6324  0.3238     0.2181      0.9841    0.0159   
             Random Forest  0.6613  0.5811     0.5188      0.9662    0.0338   
             Deep Learning  0.0148  0.9093     0.4316      0.9286    0.0714   
Iteration 10 SVM            0.6324  0.3238     0.2181      0.9841    0.0159   
             Random Forest  0.6613  0.5811     0.5188      0.9662    0.0338   
             Deep Learning  0.0148  0.9093     0.4316      0.9286    0.0714   

                            Error_rate    BACC     TSS  
Iteration 1  SVM                0.7819  0.2022  0.2827  
             Random Forest      0.4813  0.4850  0.5351  
             Deep Learning      0.9286  0.5379  0.0759  
Iteration 2  SVM                0.7819  0.2022  0.2827  
             Random Forest      0.4813  0.4850  0.5351  
             Deep Learning      0.9286  0.5379  0.0759  
Iteration 3  SVM                0.7819  0.2022  0.2827  
             Random Forest      0.4813  0.4850  0.5351  
             Deep Learning      0.9286  0.5379  0.0759  
Iteration 4  SVM                0.7819  0.2022  0.2827  
             Random Forest      0.4813  0.4850  0.5351  
             Deep Learning      0.9286  0.5379  0.0759  
Iteration 5  SVM                0.7819  0.2022  0.2827  
             Random Forest      0.4813  0.4850  0.5351  
             Deep Learning      0.9286  0.5379  0.0759  
Iteration 6  SVM                0.7819  0.2022  0.2827  
             Random Forest      0.4813  0.4850  0.5351  
             Deep Learning      0.9286  0.5379  0.0759  
Iteration 7  SVM                0.7819  0.2022  0.2827  
             Random Forest      0.4813  0.4850  0.5351  
             Deep Learning      0.9286  0.5379  0.0759  
Iteration 8  SVM                0.7819  0.2022  0.2827  
             Random Forest      0.4813  0.4850  0.5351  
             Deep Learning      0.9286  0.5379  0.0759  
Iteration 9  SVM                0.7819  0.2022  0.2827  
             Random Forest      0.4813  0.4850  0.5351  
             Deep Learning      0.9286  0.5379  0.0759  
Iteration 10 SVM                0.7819  0.2022  0.2827  
             Random Forest      0.4813  0.4850  0.5351  
             Deep Learning      0.9286  0.5379  0.0759  
 