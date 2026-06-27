#x = 10

#y = 130

#print(x+y)

#print("ples input a:")
#a = input()

#print("ples input b:")
#b = input()

#print(int(a)+int(b))

#depth=[0,120,140,0,150,80,0,10]

#s = sum(depth)
#print(s)
#l = len(depth)
#print(l)
#print(s/l)
#62.5

#for element in depth:print(element)

#def average(any_list):return(sum(any_list)/len(any_list))

#result = average(depth)
#print(result)

#import scipy
#help(scipy)


december_depth=[0,120,140,0,150,80,0,10]
january_depth=[20,180,140,0,170,170,30,30]
february_depth=[0,100,100,40,100,160,40,40]

import numpy
depth = numpy.array([december_depth,january_depth,february_depth])

print(depth)

import matplotlib.pyplot as plt

for month in depth:plt.plot(month)
plt.show()