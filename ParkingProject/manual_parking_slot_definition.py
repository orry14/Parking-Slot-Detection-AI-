import cv2
import numpy as np
import pickle

# The path to your screenshot, located inside the 'test' folder.
img = cv2.imread(r'C:\Users\Acer\Desktop\ParkingProject\test\images\parking1_mp4-0012_jpg.rf.1f5f388bc39a5a3c7415fcd02a80c86b.jpg')
# List to store the coordinates of each parking slot
parking_slots = []

# Mouse callback function to get coordinates
def mouse_callback(event, x, y, flags, params):
    """
    Handles mouse clicks to capture coordinates.
    """
    if event == cv2.EVENT_LBUTTONDOWN:
        parking_slots.append((x, y))
        cv2.circle(img, (x, y), 5, (0, 255, 0), -1)
        print(f"Captured coordinate: ({x}, {y})")

print("Click on the four corners of each parking spot. Press 'q' to save and exit.")

# Display the image and set the mouse callback
cv2.imshow('Define Parking Slots', img)
cv2.setMouseCallback('Define Parking Slots', mouse_callback)

while True:
    cv2.imshow('Define Parking Slots', img)
    # Press 'q' to quit the window and save the coordinates
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cv2.destroyAllWindows()

# Save the coordinates to a file
with open('parking_slots.pkl', 'wb') as f:
    pickle.dump(parking_slots, f)

print(f"Parking slot coordinates saved to parking_slots.pkl")