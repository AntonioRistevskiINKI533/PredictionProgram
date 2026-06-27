import pandas as pd
import numpy as np

grades = pd.read_csv('class_grades.csv')
grades.head()
#print(grades.describe())

#print(grades.head(100))

grades['grade'] = np.round((0.1 * grades.homewk1 + 0.1 * grades.
homewk2 + 0.25 * grades.midterm + 0.1 * grades.partic +
0.45 * grades.exam), 0)

#print (grades.tail())
print (grades)

def calc_letter(row):
    if row.grade > 90:
        letter_grade = 'A'
    elif row.grade > 75:
        letter_grade = 'B'
    elif row.grade > 60:
        letter_grade = 'C'
    else:
        letter_grade = 'F'
    return letter_grade

grades['ltr'] = grades.apply(calc_letter, axis=1)

print (grades)