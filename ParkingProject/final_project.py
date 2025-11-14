import cv2
import numpy as np
from ultralytics import YOLO

# IMPORTANT: The path to your model file, 'weights.pt', and your video file are now correct.
model = YOLO('weights.pt')
cap = cv2.VideoCapture('parking1.mp4')

# Load the saved parking slot coordinates from the text file
print("[INFO] Loading parking coordinates ...")
with open("slot_coordinates.txt", "r") as file:
    lines = file.readlines()

# The coordinates in the text file are space-separated, we need to parse them
parking_lot_coords = []
for line in lines:
    coords = [int(p) for p in line.strip().split()]
    top_left = (coords[0], coords[1])
    top_right = (coords[2], coords[3])
    bottom_right = (coords[4], coords[5])
    bottom_left = (coords[6], coords[7])
    coord = np.array([top_left, top_right, bottom_right, bottom_left])
    parking_lot_coords.append(coord)
print(f"[INFO] Loaded {len(parking_lot_coords)} parking spots.")

# Main detection loop
print("Starting real-time parking detection. Press 'q' to exit.")

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        print("[ERROR] Failed to initialize camera. Reached end of video.")
        break

    # Resize the frame to match the dimensions of the original training images
    frame = cv2.resize(frame, (1300, 650))
    
    # Get predictions from the YOLO model
    results = model.predict(frame, show=False)
    
    # Get the results for the first frame (since we are processing one frame at a time)
    result = results[0]

    available_slots = len(parking_lot_coords)
    
    # Check each parking spot for occupancy
    for i, slot_coords in enumerate(parking_lot_coords):
        
        # Check if a detected car's center point is inside the parking slot's polygon
        is_occupied = False
        if result.boxes:
            for box in result.boxes:
                # The class ID is stored in box.cls
                class_id = int(box.cls[0].item())
                
                # Check if the detected object is a 'car' (usually class ID 0, check your data.yaml for confirmation)
                if class_id == 0:  
                    # Get the center point of the car's bounding box
                    car_coords = box.xyxy[0].tolist()
                    cx = int((car_coords[0] + car_coords[2]) // 2)
                    cy = int((car_coords[1] + car_coords[3]) // 2)
                    
                    # Check if the car's center is inside the parking slot's polygon using a robust function
                    if cv2.pointPolygonTest(slot_coords, (cx, cy), False) >= 0:
                        is_occupied = True
                        break # Found a car, no need to check other cars for this slot

        if is_occupied:
            color = (0, 0, 255)  # Red for occupied
            status_text = "Occupied"
            available_slots -= 1
        else:
            color = (0, 255, 0)  # Green for vacant
            status_text = "Vacant"
        
        # Draw the polygon around the parking slot
        cv2.polylines(frame, [slot_coords], True, color, 2)
        cv2.putText(frame, status_text, (slot_coords[0][0], slot_coords[0][1] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        
    # Display the final frame
    cv2.putText(frame, f"Available Slots: {available_slots}", (50, 25), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
    cv2.imshow("Smart Parking System", frame)
    
    # Break the loop if 'q' is pressed
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()