import os
import time
import numpy as np
from picamera2 import Picamera2, Preview
from PIL import Image
from pycoral.adapters import common, segment
from pycoral.utils.edgetpu import make_interpreter

# Fixed paths for the segmentation model
SEGMENT_MODEL_PATH = "test_data/deeplabv3_mnv2_pascal_quant_edgetpu.tflite"

# Directories for storing captured images and segmented images
IMAGE_DIR = "camera_images"
SEGMENTED_DIR = "segmented_images"
os.makedirs(IMAGE_DIR, exist_ok=True)
os.makedirs(SEGMENTED_DIR, exist_ok=True)

def capture_image_with_picamera2(picam2, image_path):
    """
    Main purpose:
      Captures an image using Picamera2 with a countdown and saves it to the specified path.

    Arguments:
      picam2: The initialized Picamera2 object.
      image_path: The file path where the captured image will be saved.

    Internal Working:
      1. Prints a countdown from 5 to 1 with one-second intervals.
      2. Calls picam2.capture_file() to capture and save the image.
      3. Prints a confirmation message with the file path.
    """
    print("Capturing the image in:")
    for i in range(5, 0, -1):
        print(f"{i}...")
        time.sleep(1)
    picam2.capture_file(image_path)
    print(f"Image captured and saved as {image_path}")

def create_pascal_label_colormap():
    """
    Main purpose:
      Creates a label colormap used in the PASCAL VOC segmentation benchmark.

    Arguments:
      None.

    Internal Working:
      1. Initializes a 256x3 array of zeros.
      2. Fills the colormap by bit-shifting the index values to create a unique RGB color for each label.
      3. Returns the resulting colormap.
    """
    colormap = np.zeros((256, 3), dtype=int)
    indices = np.arange(256, dtype=int)
    for shift in reversed(range(8)):
        for channel in range(3):
            colormap[:, channel] |= ((indices >> channel) & 1) << shift
        indices >>= 3
    return colormap

def label_to_color_image(label):
    """
    Main purpose:
      Maps a 2D segmentation label array to a color image using the PASCAL VOC colormap.

    Arguments:
      label: A 2D numpy array of integer type containing the segmentation labels.

    Internal Working:
      1. Checks that the label has 2 dimensions.
      2. Retrieves the colormap via create_pascal_label_colormap().
      3. Verifies that no label value exceeds the colormap length.
      4. Returns a new array where each label is replaced by its corresponding RGB color.
    """
    if label.ndim != 2:
        raise ValueError('Expect 2-D input label')
    colormap = create_pascal_label_colormap()
    if np.max(label) >= len(colormap):
        raise ValueError('label value too large.')
    return colormap[label]

def run_semantic_segmentation(interpreter, image, keep_aspect_ratio=True):
    """
    Main purpose:
      Runs semantic segmentation on the given image using the provided interpreter and returns
      an output image that concatenates the resized input image and the segmentation mask.

    Arguments:
      interpreter: The Edge TPU interpreter loaded with the segmentation model.
      image: A PIL.Image instance to be segmented.
      keep_aspect_ratio (optional): A boolean flag that, if True, preserves the image's aspect ratio
                                    when resizing. Default is True.

    Internal Working:
      1. Retrieves the model's expected input size (width, height).
      2. If keep_aspect_ratio is True, uses common.set_resized_input() to resize the image with aspect ratio preserved.
         Otherwise, it resizes directly and sets the input.
      3. Calls interpreter.invoke() to run inference.
      4. Retrieves the segmentation output using segment.get_output().
      5. If the output has 3 dimensions, applies np.argmax() to obtain the final label map.
      6. Removes any padded areas by cropping the result to the resized image dimensions.
      7. Converts the label map to a color image via label_to_color_image().
      8. Creates a new output image that concatenates the resized input and the mask side by side.
      9. Returns the concatenated output image.
    """
    # Get expected input dimensions
    width, height = common.input_size(interpreter)
    if keep_aspect_ratio:
        resized_img, _ = common.set_resized_input(interpreter, image.size,
                                                  lambda size: image.resize(size, Image.LANCZOS))
    else:
        resized_img = image.resize((width, height), Image.LANCZOS)
        common.set_input(interpreter, resized_img)
    interpreter.invoke()
    result = segment.get_output(interpreter)
    if len(result.shape) == 3:
        result = np.argmax(result, axis=-1)
    new_width, new_height = resized_img.size
    result = result[:new_height, :new_width]
    mask_img = Image.fromarray(label_to_color_image(result).astype(np.uint8))
    # Create an output image that concatenates the resized input and segmentation mask
    output_img = Image.new('RGB', (2 * new_width, new_height))
    output_img.paste(resized_img, (0, 0))
    output_img.paste(mask_img, (width, 0))
    return output_img

def main():
    """
    Main purpose:
      Coordinates the process of capturing an image via the camera (with user satisfaction loop)
      and running semantic segmentation on the accepted image.

    Internal Working:
      1. Initializes and configures the camera using Picamera2; starts the preview.
      2. Loads the segmentation model interpreter with the fixed model path and allocates tensors.
      3. Enters an outer loop where the user is asked if they want to capture a new image.
         - If the user answers 'no', the program exits.
      4. Within an inner loop:
         - Captures an image to a temporary file with a countdown.
         - Displays the captured image and asks the user if they are satisfied.
         - If not satisfied, deletes the temporary file and repeats.
         - If satisfied, saves the image under a unique name and exits the inner loop.
      5. Runs semantic segmentation on the saved image by calling run_semantic_segmentation().
      6. Saves and displays the segmented output image.
      7. Repeats the outer loop for additional captures.
      8. Ensures the camera resources are cleaned up on exit.
    """
    # Initialize camera and start preview
    picam2 = Picamera2()
    preview_config = picam2.create_preview_configuration()
    picam2.configure(preview_config)
    picam2.start_preview(Preview.QTGL)
    picam2.start()

    # Load segmentation model and allocate tensors
    interpreter = make_interpreter(SEGMENT_MODEL_PATH, device=':0')
    interpreter.allocate_tensors()

    image_count = 0

    try:
        while True:
            # Outer loop: Ask if the user wants to capture a new image
            capture_new = input("Do you want to capture an image? (Yes/No): ").strip().lower()
            if capture_new != "yes":
                print("Exiting program.")
                break

            # Inner loop: Capture until the user is satisfied
            while True:
                temp_image_path = os.path.join(IMAGE_DIR, "temp_capture.jpg")
                capture_image_with_picamera2(picam2, temp_image_path)

                # Open and display the captured image for review
                temp_image = Image.open(temp_image_path)
                temp_image.show()

                satisfied = input("Are you satisfied with the image? (Yes/No): ").strip().lower()
                if satisfied == "yes":
                    image_count += 1
                    final_image_name = f"camera_image_{image_count}.jpg"
                    final_image_path = os.path.join(IMAGE_DIR, final_image_name)
                    temp_image.save(final_image_path)
                    print(f"Image saved as {final_image_path}")
                    break
                else:
                    print("Let's try capturing the image again.")
                    if os.path.exists(temp_image_path):
                        os.remove(temp_image_path)

            # Run semantic segmentation on the accepted image
            image = Image.open(final_image_path)
            segmented_image = run_semantic_segmentation(interpreter, image, keep_aspect_ratio=True)

            # Save and display the segmented image
            segmented_image_name = f"segmented_image_{image_count}.jpg"
            segmented_image_path = os.path.join(SEGMENTED_DIR, segmented_image_name)
            segmented_image.save(segmented_image_path)
            segmented_image.show()
            print(f"Segmented image saved as {segmented_image_path}\n")

    finally:
        # Clean up camera resources
        picam2.stop_preview()
        picam2.stop()



if __name__ == "__main__":
    main()
