import pandas as pd
import numpy as np
from scipy.stats import stats

grades = pd.read_csv('class_grades.csv')

student = 'Bhirasri, Silpa'
y_values = [] # create an empty list
for column in ['homewk1', 'homewk2', 'midterm', 'partic', 'exam']:
 y_values.append(grades[grades.name == student][column].iloc[0])
# Append each grade in the order it appears in the dataframe.
print (y_values)

x = np.array([1, 2, 3, 4, 5])
print(x)
y = np.array(y_values)
print(y)
slope, intercept, r, p, slope_std_err = stats.linregress(x, y)
# This automatically calculates the slope, intercept, Pearson correlation, coefficient (r), and two other statistics I won't use here.

print (slope, intercept, r, p)
print(slope_std_err)