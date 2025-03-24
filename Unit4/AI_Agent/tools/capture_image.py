import os
import time
from datetime import datetime
from picamera2 import Picamera2, Preview
from PIL import Image

from tools.base_tool import Tool  # Importing the base class


class CaptureImageTool(Tool):
    """
    A tool that captures an image using picamera2 and returns the final file path.
    """
    
    def __init__(self):
        print('Capture image tool initialized')
		
    def run(self, arguments=None):
        """
        Interactively captures an image from the user.
        arguments = {
            "file_path": Optional[str]  # e.g. "my_photo.jpg" or "/home/pi/images/" or ""
        }

        Returns:
            (bool, str):
              - bool: True if successful, False on error or user cancellation.
              - str: The path to the saved image or an error message.
        """
        if arguments is None:
            arguments = {}

        desired_path = arguments.get("file_path", "").strip()
        directory, filename = self._parse_output_path(desired_path)
        temp_image_path = os.path.join(directory, "temp_capture.jpg")
        final_image_path = os.path.join(directory, filename)

        # Initialize camera
        picam2 = Picamera2()
        preview_config = picam2.create_preview_configuration()
        picam2.configure(preview_config)
        picam2.start_preview(Preview.QTGL)
        picam2.start()

        try:
            # Outer loop: confirm the user wants to capture an image
            while True:
                answer = input("\nDo you want to capture an image? (Yes/No): ").strip().lower()
                if answer != "yes":
                    print("User declined to capture an image. Exiting tool.")
                    return False, "Cancelled by user"

                # Inner loop: retake until user is satisfied
                while True:
                    # 10-second countdown
                    print("\nCapturing the image in:")
                    for i in range(10, 0, -1):
                        print(f"{i}...")
                        time.sleep(1)

                    picam2.capture_file(temp_image_path)
                    print(f"\nTemporary image captured at {temp_image_path}")

                    # Preview the image using Pillow
                    temp_img = Image.open(temp_image_path)
                    temp_img.show()

                    satisfied = input("Are you satisfied with this image? (Yes/No): ").strip().lower()
                    if satisfied == "yes":
                        temp_img.save(final_image_path)
                        print(f"Final image saved at: {final_image_path}")
                        # Remove the temporasry image
                        if os.path.exists(temp_image_path):
                            os.remove(temp_image_path)                            
                        return True, final_image_path
                    else:
                        print("Discarding temporary image. Retaking...")
                        if os.path.exists(temp_image_path):
                            os.remove(temp_image_path)
        finally:
            # Cleanup camera resources
            picam2.stop_preview()
            picam2.stop()

    def _parse_output_path(self, desired_path):
        """
        Checks the user-supplied path and decides where the final image will be stored.
        1) If a full path is given (absolute, e.g., /home/pi/my_photo.jpg),
           use that exact directory and file name.
        2) If it's just a filename, store in local 'captured_images/' folder.
        3) If it's a directory, store in that directory with a timestamp-based file name.
        4) If empty, use 'captured_images/' with a timestamp-based name.
        Returns (directory, filename).
        """

        # Default folder if only a name or nothing is provided
        default_folder = "captured_images"

        # Remove any trailing slash to standardize checks
        desired_path = desired_path.strip()
        if desired_path.endswith("/"):
            desired_path = desired_path[:-1]

        if not desired_path:
            # No path given
            # Use default folder + unique name
            directory = default_folder
            filename = f"captured_image_{int(time.time())}.jpg"

        # Check if it's an absolute path or a relative path    
        elif os.path.isabs(desired_path):
            # Full absolute path
            # This is a complete path; split it into dir + file
            directory, file_part = os.path.split(desired_path)
            if "." in file_part:
                # We have a valid filename with an extension
                filename = file_part
            else:
                # The user gave an absolute directory
                directory = desired_path
                filename = f"captured_image_{int(time.time())}.jpg"
        else:
            # It's not absolute, so it could be a file or a relative directory
            # Check if it has an extension (assuming that means it's a file)
            if "." in desired_path:
                # It's a filename
                directory = default_folder
                filename = desired_path
            else:
                # It's a relative directory
                directory = desired_path
                filename = f"captured_image_{int(time.time())}.jpg"

        # Ensure directory exists
        os.makedirs(directory, exist_ok=True)
        return directory, filename
