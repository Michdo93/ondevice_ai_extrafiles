import os
import time
from picamera2 import Picamera2, Preview
from PIL import Image, ImageDraw
from pycoral.adapters import common, detect
from pycoral.utils.dataset import read_label_file
from pycoral.utils.edgetpu import make_interpreter

# Fixed paths for the object detection model and labels
MODEL_PATH = "test_data/ssd_mobilenet_v2_coco_quant_postprocess_edgetpu.tflite"
LABELS_PATH = "test_data/coco_labels.txt"

# Directories for storing captured and annotated images
IMAGE_DIR = "camera_images"
ANNOTATED_DIR = "annotated_images"
os.makedirs(IMAGE_DIR, exist_ok=True)
os.makedirs(ANNOTATED_DIR, exist_ok=True)

def capture_image_with_picamera2(picam2, image_path):
    """
    Captures an image using Picamera2 and saves it to the specified path.
    """
    print("Capturing the image in:")
    for i in range(5, 0, -1):
        print(f"{i}...")
        time.sleep(1)
    picam2.capture_file(image_path)
    print(f"Image captured and saved as {image_path}")

def draw_objects(draw, objs, labels):
    """
    Draws the bounding box and label for each object on the image.
    """
    for obj in objs:
        bbox = obj.bbox
        draw.rectangle([(bbox.xmin, bbox.ymin), (bbox.xmax, bbox.ymax)], outline='red')
        draw.text((bbox.xmin + 10, bbox.ymin + 10),
                  '%s\n%.2f' % (labels.get(obj.id, obj.id), obj.score),
                  fill='red')

def run_object_detection(interpreter, image, threshold=0.4):
    """
    Runs object detection on the given image using the provided interpreter.
    Returns the detected objects.
    """
    # Resize the image to match the model input and get the scale factor
    _, scale = common.set_resized_input(interpreter, image.size,
                                          lambda size: image.resize(size, Image.LANCZOS))
    interpreter.invoke()
    objs = detect.get_objects(interpreter, threshold, scale)
    return objs

def main():
    # Initialize the camera
    picam2 = Picamera2()
    preview_config = picam2.create_preview_configuration()
    picam2.configure(preview_config)
    picam2.start_preview(Preview.QTGL)
    picam2.start()

    # Load the object detection model and allocate tensors
    interpreter = make_interpreter(MODEL_PATH)
    interpreter.allocate_tensors()
    labels = read_label_file(LABELS_PATH)

    image_count = 0

    try:
        while True:
            # Ask the user if they want to capture a new image
            capture_new = input("Do you want to capture an image? (Yes/No): ").strip().lower()
            if capture_new != "yes":
                print("Exiting program.")
                break
            
            # Inner loop: capture until the user is satisfied with the image
            while True:
                temp_image_path = os.path.join(IMAGE_DIR, "temp_capture.jpg")
                capture_image_with_picamera2(picam2, temp_image_path)
                
                # Open and display the captured image
                temp_image = Image.open(temp_image_path)
                temp_image.show()
                
                satisfied = input("Are you satisfied with the image? (Yes/No): ").strip().lower()
                if satisfied == "yes":
                    # Save the temporary image with a new permanent name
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
            
            # Run object detection on the saved image
            image = Image.open(final_image_path)
            objs = run_object_detection(interpreter, image, threshold=0.4)
            
            print("-------OBJECT DETECTION RESULTS--------")
            if not objs:
                print("No objects detected.")
            else:
                for obj in objs:
                    print(f"Label: {labels.get(obj.id, obj.id)}")
                    print(f"  id:    {obj.id}")
                    print(f"  score: {obj.score}")
                    print(f"  bbox:  {obj.bbox}")
            
            # Annotate the image with detection results
            annotated_image = image.convert('RGB')
            draw = ImageDraw.Draw(annotated_image)
            draw_objects(draw, objs, labels)
            
            # Save and display the annotated image
            annotated_image_name = f"annotated_image_{image_count}.jpg"
            annotated_image_path = os.path.join(ANNOTATED_DIR, annotated_image_name)
            annotated_image.save(annotated_image_path)
            annotated_image.show()
            print(f"Annotated image saved as {annotated_image_path}\n")
            
    finally:
        # Cleanup the camera resources
        picam2.stop_preview()
        picam2.stop()


if __name__ == "__main__":
    main()
