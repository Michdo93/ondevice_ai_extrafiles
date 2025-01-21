from picamera2 import Picamera2, Preview
import time

# Initialize Picamera2
picam2 = Picamera2()

# Set up a preview window
picam2.start_preview(Preview.QTGL)  # Use QT-based preview (hardware-accelerated)

# Get the default configuration for preview
preview_config = picam2.create_preview_configuration()
picam2.configure(preview_config)

# Start the camera
picam2.start()
print("Camera is working! Preview will run for 10 seconds. Press Ctrl+C to stop early.")

try:
    time.sleep(10)  # Keep the preview running for 10 seconds
finally:
    # Stop the camera
    picam2.stop_preview()
    picam2.stop()
