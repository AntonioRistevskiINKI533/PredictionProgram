import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn import model_selection
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

from sklearn.feature_selection import SelectKBest
from sklearn.feature_selection import chi2

df = pd.read_csv('username.csv')
#df.head(5)

#abc = df.head(5)
#print(abc)

#df.info()

#print(df.shape)

#print(df.describe())

#print(df.corr())

#print(df.head(5))
#df['Passed'].replace(['yes', 'no'], [1,0], inplace=True)
#df['Passed'] Not working

print(df.head(5))

X = df.iloc[:,1:14]   #all features
Y = df.iloc[:,-1]   #target output (floods)

best_features = SelectKBest(score_func=chi2, k=3)
fit = best_features.fit(X,Y)
