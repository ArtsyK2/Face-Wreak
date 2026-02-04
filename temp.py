from ultralytics import YOLO
import os
m = os.path.join('Models', 'FaceYOLOv8.pt')
YOLO_model = YOLO(m)

results = YOLO_model('000055.jpg')
face = results[0]

for box in face.boxes:
    print(box)
    print(type(box))
    print(box.tolist())
    if max(box) <= 1.0:
        print("Normalized")
    else:
        print("Pixel coordinates")
    x1, y1, x2, y2 = box
    if x2 > x1 and y2 > y1:
        print("Likely (x1, y1, x2, y2)")
    else:
        print("Likely (xc, yc, w, h)")
