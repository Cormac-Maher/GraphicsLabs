
import numpy as np 
from matplotlib import pyplot as plt
import cv2

imgOrig = cv2.imread('ATU.jpg',)
imgGray = cv2.cvtColor(imgOrig, cv2.COLOR_BGR2GRAY)

#cv2.imshow('Grayscale', imgGray)
#cv2.waitKey(0)  
#cv2.destroyAllWindows()
nrows = 5
ncols = 3

plt.subplot(nrows, ncols,1),plt.imshow(imgOrig, cmap = 'gray')         # 
plt.title('Original'), plt.xticks([]), plt.yticks([]) 
plt.subplot(nrows, ncols,2),plt.imshow(imgGray, cmap = 'gray') 
plt.title('GrayScale'), plt.xticks([]), plt.yticks([]) 

#Guassian Blur
KernelSizeWidth = 3
KernelSizeHeight = 3
imgOut1 = cv2.GaussianBlur(imgGray,(KernelSizeWidth, KernelSizeHeight),0)              # blue of 3x3
imgOut2 = cv2.GaussianBlur(imgGray,(KernelSizeWidth + 10, KernelSizeHeight + 10),0)    # blur of 13x13

plt.subplot(nrows, ncols,3),plt.imshow(imgOut1, cmap = 'gray')   # plotting gaussian blur
plt.title('3x3 Blur'), plt.xticks([]), plt.yticks([])
plt.subplot(nrows, ncols,4),plt.imshow(imgOut2, cmap = 'gray') 
plt.title('13x13 Blur'), plt.xticks([]), plt.yticks([])

sobelHorizontal = cv2.Sobel(imgGray,cv2.CV_64F,1,0,ksize=5)  # x dir 
sobelVertical   = cv2.Sobel(imgGray,cv2.CV_64F,0,1,ksize=5)  # y dir

plt.subplot(nrows, ncols,5),plt.imshow(sobelHorizontal, cmap = 'gray')   # plotting images
plt.title('Sobel X'), plt.xticks([]), plt.yticks([])
plt.subplot(nrows, ncols,6),plt.imshow(sobelVertical, cmap = 'gray') 
plt.title('Sobel Y'), plt.xticks([]), plt.yticks([])

sobelSum = np.abs(sobelHorizontal) + np.abs(sobelVertical)               ## Combined sobel image
plt.subplot(nrows, ncols,7),plt.imshow(sobelSum, cmap = 'gray') 
plt.title('Sobel Sum'), plt.xticks([]), plt.yticks([])


cannyThreshold = 100
cannyParam2 = 300 
canny = cv2.Canny(imgGray,cannyThreshold,cannyParam2)
plt.subplot(nrows, ncols,8),plt.imshow(canny, cmap = 'gray')          # canny edge image
plt.title('Canny Edge Image'), plt.xticks([]), plt.yticks([])


                                          # Advanced Ex 1
rows, cols = sobelSum.shape
maxValue = sobelSum.max()
thresholds = [0.05 * maxValue, 0.15 * maxValue, 0.30 * maxValue]   # low, medium, high

plotNumber = 9
for threshold in thresholds:
   imgThresh = np.zeros((rows, cols))          # starts as all 0
   for r in range(rows):
      for c in range(cols):
         if sobelSum[r, c] > threshold:        # above the threshold (1)
            imgThresh[r, c] = 1                # (below stays 0)
   plt.subplot(nrows, ncols, plotNumber),plt.imshow(imgThresh, cmap = 'gray') 
   plt.title('Threshold ' + str(int(threshold))), plt.xticks([]), plt.yticks([])
   plotNumber = plotNumber + 1

                                                # Advances Ex 2

imgFloat = imgGray.astype(np.float64)           # avoids uint8 wrap around when subtracting
imgEdges = np.zeros((rows, cols))

for r in range(rows - 1):                       # row by row
   for c in range(cols - 1):                    # column by column
      diffX = imgFloat[r, c + 1] - imgFloat[r, c]    # difference with right neighbour
      diffY = imgFloat[r + 1, c] - imgFloat[r, c]    # difference with neighbour below
      imgEdges[r, c] = abs(diffX) + abs(diffY)

plt.subplot(nrows, ncols,12),plt.imshow(imgEdges, cmap = 'gray') 
plt.title('My First Derivative Edges'), plt.xticks([]), plt.yticks([])




plt.show()