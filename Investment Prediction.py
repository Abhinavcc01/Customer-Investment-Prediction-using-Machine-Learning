#!/usr/bin/env python
# coding: utf-8

# In[2]:


import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression

#for confusion a matrix, accuracy, precision and recall
from sklearn.metrics import confusion_matrix, accuracy_score
from sklearn.metrics import precision_score, recall_score, f1_score


# In[3]:


#import data 
df=pd.read_csv(r"C:\Users\HP\Desktop\Intotalent\Python\Data Files used in Projects\Data Files used in Projects\Investment.csv")


# In[4]:


df.shape


# In[5]:


df.head()


# In[6]:


df['Invested']=df['Invested'].replace(['Yes','No'],[1,0])


# In[7]:


df.tail()


# In[8]:


df.dtypes


# In[9]:


#check missing values
df.isnull().sum()


# In[10]:


plt.boxplot(df['age'])
plt.show()


# In[11]:


plt.boxplot(df['cons_conf_idx'])
plt.show()


# In[ ]:


plt.boxplot(df['duration'])
plt.show()


# In[13]:


plt.boxplot(df['emp_var_rate'])
plt.show()


# In[14]:


plt.boxplot(df['euribor3m'])
plt.show()


# In[15]:


# Treat outliers
# User defined function for removing outliers

def remove_outliers(d,c):
    q1=d[c].quantile(0.25)
    q3=d[c].quantile(0.75)
    
    iqr=q3-q1
    
    
    ub=q3+1.5*iqr
    lb=q1-1.5*iqr
    
    good_data=d[(d[c]>lb) & (d[c]<ub)]
    
    return good_data


# In[16]:


#remove outlier from Age and cons conf idx


# In[17]:


df=remove_outliers(df,'age')
plt.boxplot(df['age'])
plt.show()


# In[18]:


df=remove_outliers(df,'cons_conf_idx')
plt.boxplot(df['cons_conf_idx'])
plt.show()


# In[4]:


df=remove_outliers(df,'duration')
plt.boxplot(df['duration'])
plt.show()


# # Check values in categorical variable to ensure ther is no issue

# In[20]:


df['job'].unique()


# In[21]:


df['marital'].unique()


# In[22]:


df['education'].unique()


# In[23]:


# Replace basic.4y, basic.6y and basic.9y with "basic"


# In[24]:


df['education']=df['education'].replace(['basic.4y','basic.6y','basic.9y'],['basic','basic','basic'])


# In[25]:


df['education'].unique()


# In[26]:


df['default'].unique()


# In[27]:


df['housing'].unique()


# In[28]:


df['loan'].unique()


# In[29]:


df['contact'].unique()


# In[30]:


df['month'].unique()


# In[31]:


df['day_of_week'].unique()


# In[32]:


df['poutcome'].unique()


# # -------------------EDA Starts------------------------
#all plots

# In[33]:


sns.pairplot(df)


# # distribution

# In[34]:


sns.distplot(df['age'])
plt.show()


# In[35]:


sns.distplot(df['duration'])
plt.show()


# In[36]:


sns.distplot(df['emp_var_rate'])
plt.show()


# # Data mix

# In[37]:


df.groupby('Invested')['Invested'].count().plot(kind='bar')


# In[38]:


df_numeric=df.select_dtypes(include=['int64','float64'])
df_numeric.head()


# In[39]:


#remove categorical variable
df_numeric=df_numeric.drop(['campaign','pdays','previous'], axis=1)


# In[40]:


#df_numeric.hesd()


# In[41]:


#heatmap
sns.heatmap(df_numeric.corr(), cmap='YlGnBu', annot=True)


# In[42]:


#drop unwanted column #,duration
col_to_drop=['contact','month','day_of_week','campaign','pdays','previous','poutcome']


# In[43]:


df=df.drop(col_to_drop, axis=1)


# In[44]:


#One-hot-encoding (dummy conversion)
df_categorical=df.select_dtypes(include='object')
df_categorical


# In[45]:


#Create dummies
df_dummies=pd.get_dummies(df_categorical, drop_first=True)
df_dummies.head()


# In[46]:


#Create final data
df_final=pd.concat([df_numeric,df_dummies], axis=1)
df_final.head()


# In[47]:


#Export prepared data to excel so that we c


# In[48]:


#create x and y
x=df_final.drop('Invested', axis=1)
y=df_final['Invested']


# In[49]:


# check x and y
print(x.shape, y.shape)


# # Feature Selection

# # Create traning and test samples

# In[50]:


xtrain, xtest, ytrain, ytest=train_test_split(x,y, test_size=0.3,random_state=999)


# In[51]:


#Check sample size
print(xtrain.shape, xtest.shape, ytrain.shape, ytest.shape)


# # Feature Selection using Chi-Square test

# In[52]:


from sklearn.feature_selection import SelectKBest
from sklearn.feature_selection import f_classif

key_features = SelectKBest(score_func=f_classif, k=4)
#to select 5 significant features

# Fit the key_features to the traning data and transform it
xtrain_selected = key_features.fit_transform(xtrain, ytrain)


# In[53]:


#get the indices of the selected features
selected_indices = key_features.get_support(indices=True)

#Get the nmaes of the selected features
selected_features = xtrain.columns[selected_indices] 


# In[54]:


selected_indices


# In[55]:


#Create x_train based on selected features
x_train=xtrain[selected_features]


# In[56]:


x_train.columns


# In[57]:


#Store KBest colums from xtest and ytest
x_test=xtest[selected_features]


# # Logistic Regression Algorithum

# In[58]:


#Instantiate logistic Rgression
logreg=LogisticRegression()


# # Model !: Build a model using all features

# In[59]:


#train the model
logreg.fit(xtrain,ytrain)


# In[61]:


# Check traning accuracy
logreg.score(xtrain,ytrain)


# # Model 2:Using selected K(4) Best Variable
# 
#  * Built a model with 5 variables,Accuracy was 0.93
#   * Built anoyher nodel with 4 variable,Accuracy was 0.90 hence continued with k=4

# In[62]:


#train  the model using xtrain and ytrain (fit the model)
logreg.fit(x_train,ytrain)


# In[63]:


logreg.score(x_train,ytrain)


# In[64]:


#predict investment using test data
lr_predicted=logreg.predict(x_test)


# In[65]:


logreg.score(x_test,ytest)


# In[66]:


#print confusion matrix
confusion_matrix(ytest, lr_predicted)


# In[67]:


(10235+158)/(10235+158+654+181)


# # Score to check Model Performance
# 
#  * Accuracy=(TN+TP)/(TN+TP+FN+FP)
#  * Precision=TP/(TP+FP)
#  
#  * Recall=TP/(TP+FN)
#  * F-score=2xPrecision*Recall(Precision+Recall)

# In[68]:


#Store logistic regression scores in seprate variable
lr_accuracy=accuracy_score(ytest, lr_predicted)
lr_precision=precision_score(ytest, lr_predicted)
lr_recall=recall_score(ytest, lr_predicted)
lr_fscore=f1_score(ytest, lr_predicted)


# In[69]:


col=['Model','Accuracy', 'Precision','Recall','F1-Score']
data=[["Log Reg", lr_accuracy,lr_precision,lr_recall,lr_fscore]]
ml_summary=pd.DataFrame(data, columns=col)
ml_summary


# # KNN (k-nearest neighbors)Algorithm

# In[70]:


#import knn library from sklearn
from sklearn.neighbors import KNeighborsClassifier


# In[71]:


#Create model object
knn=KNeighborsClassifier(n_neighbors=5, metric='euclidean')


# In[72]:


#fit knn model
knn.fit(x_train, ytrain)


# In[74]:


knn_predicted=knn.predict(x_test)


# In[75]:


knn_accuracy=accuracy_score(ytest, knn_predicted)
knn_precision=precision_score(ytest, knn_predicted)
knn_recall=recall_score(ytest, knn_predicted)
knn_fscore=f1_score(ytest, knn_predicted)


# In[77]:


col=['Model','Accuracy', 'Precision','Recall','F1-Score']
data=[["Log Reg", lr_accuracy,lr_precision,lr_recall,lr_fscore],
     ["KNN", knn_accuracy,knn_precision,knn_recall,knn_fscore]]
ml_summary=pd.DataFrame(data, columns=col)
ml_summary

