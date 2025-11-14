import cv2
import numpy as np
import pickle
from ultralytics import YOLO

# The path to your model file, 'weights.pt', which is in the main folder.
model = YOLO('weights.pt')

# Load the saved parking slot coordinates
with open('parking_slots.pkl', 'rb') as f:
    raw_slots = pickle.load(f)

# The coordinates are saved as a flat list, so we need to group them into sets of four for each spot
parking_slots = [raw_slots[i:i + 4] for i in range(0, len(raw_slots), 4)]

# The path to your video file, 'parking1.mp4', which is in the main folder.
cap = cv2.VideoCapture('parking1.mp4')

# Keep track of the previous state of each parking slot
previous_slot_status = [False] * len(parking_slots)

print("Starting real-time parking detection. Press 'q' to exit.")

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    # Get predictions from the YOLO model. I've added a 'conf' parameter here to lower the confidence threshold.
    # The default is often 0.25, so we can try lowering it to 0.1 to see more detections.
    results = model.predict(source=frame, show=False, conf=0.1)
    
    # NEW DIAGNOSTIC LINE: Print the number of detected boxes.
    # If this prints '0', your model isn't detecting anything.
    if results[0].boxes:
        print(f"Detected {len(results[0].boxes)} objects.")
    else:
        print("Detected 0 objects.")
    
    # Get the bounding boxes of detected cars
    # The '.boxes' attribute contains information about all detected objects, including their class, confidence, and bounding box coordinates.
    car_boxes = results[0].boxes.xyxy.cpu().numpy()

    # Create a new list for the current status of each slot
    current_slot_status = [False] * len(parking_slots)
    occupied_count = 0
    
    # Check each parking slot for occupancy
    for i, slot_coords in enumerate(parking_slots):
        slot_occupied = False
        
        # Calculate the bounding box for the parking slot from the four corner points
        x_min = min(p[0] for p in slot_coords)
        y_min = min(p[1] for p in slot_coords)
        x_max = max(p[0] for p in slot_coords)
        y_max = max(p[1] for p in slot_coords)
        
        # Check for overlap with any car bounding box
        for car_box in car_boxes:
            car_x1, car_y1, car_x2, car_y2 = car_box
            
            # Simple overlap check
            if (car_x1 < x_max and car_x2 > x_min and car_y1 < y_max and car_y2 > y_min):
                slot_occupied = True
                break
        
        current_slot_status[i] = slot_occupied
        if slot_occupied:
            occupied_count += 1

        # Check for state change to detect entry/exit
        if previous_slot_status[i] is not None:
            if current_slot_status[i] and not previous_slot_status[i]:
                print(f"Slot {i+1}: Car Entered. Slot Booked!")
            elif not current_slot_status[i] and previous_slot_status[i]:
                print(f"Slot {i+1}: Car Left. Booking Completed!")

        # Draw a rectangle and status text on the frame
        color = (0, 0, 255) if slot_occupied else (0, 255, 0)
        status_text = "Occupied" if slot_occupied else "Vacant"
        
        cv2.rectangle(frame, (x_min, y_min), (x_max, y_max), color, 2)
        cv2.putText(frame, status_text, (x_min, y_min - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        
    # Update the previous status list for the next frame
    previous_slot_status = current_slot_status
    
    # Display the final frame
    available_slots = len(parking_slots) - occupied_count
    cv2.putText(frame, f"Available Slots: {available_slots}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
    cv2.imshow('Smart Parking System', frame)
    
    # Break the loop if 'q' is pressed
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()