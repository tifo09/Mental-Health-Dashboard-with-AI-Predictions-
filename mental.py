import pandas as pd
import numpy as np
import re
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
import pickle

df= pd.read_csv("Mental_Health_dataset1.csv")

df['SelfEmployed']=df['SelfEmployed'].fillna('unknown')
cross_tab=pd.crosstab(index=[df['FamilyHistory'],df['Gender']], columns=df['Treatment'])
cross_tab_prop=cross_tab.div(cross_tab.sum(axis=1),axis=0)*100
cross_tab_prop.plot(kind='bar', stacked=True, figsize=(10, 6), color=['#e74c3c', '#2ecc71'])
plt.title('treatment distrbution by family history and gender')
plt.ylabel('percentage(%)')
plt.xlabel('family history, gender')

plt.xticks(rotation=45,ha='right')
plt.legend(title='took treatment?', labels=['no','yes'],loc='lower left')
plt.tight_layout()
#plt.show()

cross_tab_Occupation=pd.crosstab(index=[df['Occupation'],df['Gender']], columns=df['Treatment'])
cross_tab_DaysIndoors=pd.crosstab(index=[df['DaysIndoors'],df['Gender']], columns=df['Treatment'])


mapping_DaysIndoors_dict={
    'Go out Every day': 0,
    '1-14 days': 1,
    '15-30 days': 2,
    '31-60 days': 3,
    'More than 2 months': 4
}


df['DaysIndoors_Encoded']=df['DaysIndoors'].map(mapping_DaysIndoors_dict)

mapping_MoodSwings_dict={
    'Low': 0,
    'Medium': 1,
    'High': 2,
}


df['MoodSwings_Encoded']=df['MoodSwings'].map(mapping_MoodSwings_dict)
df = df.drop(columns=['DaysIndoors', 'MoodSwings'])

columns_to_encode = [
    'Gender','Country','Occupation' ,'SelfEmployed', 'FamilyHistory','Treatment',
    'HabitsChange','MentalHealthHistory', 'IncreasingStress', 'SocialWeakness', 
    'CopingStruggles', 'WorkInterest','SocialWeakness.1', 'MentalHealthInterview', 'CareOptions'
]

for col in columns_to_encode:
    if col in df.columns:
        df[col]=df[col].astype('category').cat.codes
df.to_csv('cleaned.csv',index=False)
x=df.drop(columns=['Treatment'])
y=df['Treatment']
x_train, x_test, y_train, y_test=train_test_split(x,y,test_size=0.2, random_state=42)

#print (df.dtypes)
model = LogisticRegression(max_iter=1000)
model.fit(x_train,y_train)

y_pred=model.predict(x_test)
accuracy= accuracy_score(y_test,y_pred)

with open('medical_model.pkl','wb')as file:
    pickle.dump(model,file)
    x_all=df.drop(columns=['Treatment'])
    df['Model_Predictions']=model.predict(x_all)

df.to_csv("Mental_Health_Predictions.csv", index=False)
print ("done")
print(f"accuracy pred:{accuracy*100:.2f}%")
print("ready okay")
