import numpy as np 
from matplotlib import pyplot as plt
import cv2
import copy
from ultralytics import YOLO
import cv2

imgOrig = cv2.imread('ATU1.jpg',)
imgGray = cv2.cvtColor(imgOrig, cv2.COLOR_BGR2GRAY)

nrows = 5
ncols = 3

plt.subplot(nrows, ncols,1),plt.imshow(imgGray, cmap = 'gray') 
plt.title('GrayScale ATU1'), plt.xticks([]), plt.yticks([])

dst = cv2.cornerHarris(imgGray, 2, 3, 0.04) 
dst = cv2.dilate(dst, None)

imgHarris = copy.deepcopy(imgOrig)
threshold = 0.01;                             #number between 0 and 1 – e.g. 0.01 
imgHarris[dst>threshold*dst.max()]=[0, 0, 255]    #BGR values to mark corners (red)

plt.subplot(nrows, ncols,2),plt.imshow(cv2.cvtColor(imgHarris, cv2.COLOR_BGR2RGB)) 
plt.title('Harris Corners'), plt.xticks([]), plt.yticks([])

# Ex 6
maxCorners = 100          # experiment with different values
qualityLevel = 0.01
minDistance = 10

corners = cv2.goodFeaturesToTrack(imgGray, maxCorners, qualityLevel, minDistance)
corners = corners.astype(np.int32)    #convert corners values to integer

# Ex 7
imgShiTomasi = copy.deepcopy(imgOrig)

# Ex 8
for i in corners:
    x, y = i.ravel()
    cv2.circle(imgShiTomasi, (x, y), 10, (0, 0, 255), -1)   # (B, G, R) = red

# Ex 9
plt.subplot(nrows, ncols,3),plt.imshow(cv2.cvtColor(imgShiTomasi, cv2.COLOR_BGR2RGB)) 
plt.title('Shi-Tomasi, maxCorners=%d' % maxCorners), plt.xticks([]), plt.yticks([])

# Ex 10
orb = cv2.ORB_create()                 # initiate ORB detector
kp = orb.detect(imgGray, None)         # find the keypoints with ORB
kp, des = orb.compute(imgGray, kp)     # compute the descriptors with ORB

# Ex 11
imgORB = cv2.drawKeypoints(imgOrig, kp, None, color=(0, 255, 0), flags=0)   # green keypoints

plt.subplot(nrows, ncols,4),plt.imshow(cv2.cvtColor(imgORB, cv2.COLOR_BGR2RGB)) 
plt.title('ORB Keypoints'), plt.xticks([]), plt.yticks([])

# All code again with different image
imgOrig = cv2.imread('house1.jpg',)
imgGray = cv2.cvtColor(imgOrig, cv2.COLOR_BGR2GRAY)
nrows = 5
ncols = 3
plt.subplot(nrows, ncols,1),plt.imshow(imgGray, cmap = 'gray') 
plt.title('GrayScale house'), plt.xticks([]), plt.yticks([])
dst = cv2.cornerHarris(imgGray, 2, 3, 0.04) 
dst = cv2.dilate(dst, None)
imgHarris = copy.deepcopy(imgOrig)
threshold = 0.01;                             #number between 0 and 1 – e.g. 0.01 
imgHarris[dst>threshold*dst.max()]=[0, 0, 255]    #BGR values to mark corners (red)
plt.subplot(nrows, ncols,2),plt.imshow(cv2.cvtColor(imgHarris, cv2.COLOR_BGR2RGB)) 
plt.title('Harris Corners'), plt.xticks([]), plt.yticks([])
# Ex 6
maxCorners = 100          # experiment with different values
qualityLevel = 0.01
minDistance = 10
corners = cv2.goodFeaturesToTrack(imgGray, maxCorners, qualityLevel, minDistance)
corners = corners.astype(np.int32)    #convert corners values to integer
# Ex 7
imgShiTomasi = copy.deepcopy(imgOrig)
# Ex 8
for i in corners:
    x, y = i.ravel()
    cv2.circle(imgShiTomasi, (x, y), 10, (0, 0, 255), -1)   # (B, G, R) = red
# Ex 9
plt.subplot(nrows, ncols,3),plt.imshow(cv2.cvtColor(imgShiTomasi, cv2.COLOR_BGR2RGB)) 
plt.title('Shi-Tomasi, maxCorners=%d' % maxCorners), plt.xticks([]), plt.yticks([])
# Ex 10
orb = cv2.ORB_create()                 # initiate ORB detector
kp = orb.detect(imgGray, None)         # find the keypoints with ORB
kp, des = orb.compute(imgGray, kp)     # compute the descriptors with ORB
# Ex 11
imgORB = cv2.drawKeypoints(imgOrig, kp, None, color=(0, 255, 0), flags=0)   # green keypoints
plt.subplot(nrows, ncols,4),plt.imshow(cv2.cvtColor(imgORB, cv2.COLOR_BGR2RGB)) 
plt.title('ORB Keypoints'), plt.xticks([]), plt.yticks([])



model = YOLO("yolo26n.pt")

for r in model("traffic.mp4", stream=True):
    frame = r.plot()                       # frame with boxes and labels drawn
    cv2.imshow("YOLO traffic", frame)

    # prints what was found in the frame
    for box in r.boxes:
        name = model.names[int(box.cls)]
        print(f"{name}: {float(box.conf):.2f}")

    if cv2.waitKey(1) & 0xFF == ord("q"):  # press q to quit
        break

cv2.destroyAllWindows()

cap = cv2.VideoCapture("traffic.mp4")

# Ex 2: only detect one class. COCO ids: 2=car, 3=motorcycle, 5=bus, 7=truck
TARGET_CLASSES = [2]            # cars only; use [2, 3, 5, 7] for all vehicles

unique_ids = set()              # Ex 3

while cap.isOpened():
    success, frame = cap.read()
    if not success:
        break

    results = model.track(frame, persist=True, tracker="bytetrack.yaml",
                          classes=TARGET_CLASSES)
    result = results[0]

    # IDs only exist once the tracker has assigned them
    if result.boxes is not None and result.boxes.is_track:
        track_ids = result.boxes.id.int().cpu().tolist()
        unique_ids.update(track_ids)

    annotated = result.plot()   # boxes now show the track ID too
    cv2.putText(annotated, f"Unique cars: {len(unique_ids)}", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)
    cv2.imshow("YOLO tracking", annotated)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
print("Total unique objects tracked:", len(unique_ids))

plt.show()
