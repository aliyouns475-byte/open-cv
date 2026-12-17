import cv2
from ultralytics import YOLO

device = "cpu"
print(f"Using device: {device}")

model = YOLO("yolo11n.pt")

# 67 = cell phone في فئات COCO (41 = cup)
TARGET_CLASSES = [67]

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise RuntimeError("Could not open camera (index 0)")

cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

print("Press 'q' to quit...")
while True:
    ret, frame = cap.read()
    if not ret:
        print("Failed to grab frame")
        break

    h, w, _ = frame.shape
    mid_x, mid_y = w // 2, h // 2

    results = model.track(
        frame,
        device=device,
        classes=TARGET_CLASSES,
        conf=0.22,
        imgsz=320,
        persist=True,
        verbose=False,
    )

    annotated = results[0].plot()
    cv2.circle(annotated, (mid_x, mid_y), 5, (255, 255, 0), -1)

    boxes = results[0].boxes
    if boxes is not None and len(boxes) > 0:
        xyxy_list = boxes.xyxy.cpu().numpy()
        areas = (xyxy_list[:, 2] - xyxy_list[:, 0]) * (xyxy_list[:, 3] - xyxy_list[:, 1])
        best_idx = int(areas.argmax())

        x1, y1, x2, y2 = xyxy_list[best_idx]
        cx = int((x1 + x2) / 2)
        cy = int((y1 + y2) / 2)
        dx = cx - mid_x
        dy = cy - mid_y
        area = int(areas[best_idx])

        direction_x = "RIGHT" if dx > 25 else ("LEFT" if dx < -25 else "CENTER")

        cv2.circle(annotated, (cx, cy), 6, (0, 255, 0), -1)
        cv2.line(annotated, (mid_x, mid_y), (cx, cy), (0, 255, 255), 2)

        print(f"cx={cx}, cy={cy} | dx={dx:+d} ({direction_x}), dy={dy:+d} | area={area}")

    cv2.imshow("Humanoid Vision - YOLO", annotated)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
