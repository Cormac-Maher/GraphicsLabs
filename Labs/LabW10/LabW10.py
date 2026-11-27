
import numpy as np 
from matplotlib import pyplot as plt
import cv2
import copy

imgOrig = cv2.imread('ATU1.jpg',)
imgGray = cv2.cvtColor(imgOrig, cv2.COLOR_BGR2GRAY)

nrows = 5
ncols = 3

plt.subplot(nrows, ncols,1),plt.imshow(imgGray, cmap = 'gray') 
plt.title('GrayScale ATU1'), plt.xticks([]), plt.yticks([])

dst = cv2.cornerHarris(imgGray, 2, 3, 0.04) 
dst = cv2.dilate(dst, None)

imgHarris = copy.deepcopy(imgOrig)
plt.subplot(nrows, ncols,2),plt.imshow(imgGray, cmap = 'gray') 
plt.title('GrayScale ATU1'), plt.xticks([]), plt.yticks([])

threshold = 0.01;                             #number between 0 and 1 – e.g. 0.01 
imgHarris[dst>threshold*dst.max()]=[255, 0, 0]    #set RGB values to mark corners

