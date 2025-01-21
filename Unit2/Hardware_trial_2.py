from picamera2 import Picamera2, Preview
import tflite_runtime.interpreter as tflite
import numpy as np
import os
import time
from PIL import Image

# Set paths for the TFLite models
tflite_model_cpu = "model.tflite"  # Path to the model for CPU inference
tflite_model_tpu = "model_edgetpu.tflite"  # Path to the model for TPU inference

# Folder where captured images are stored
image_folder = "camera_images"
os.makedirs(image_folder, exist_ok=True)

# Define class names corresponding to the model output classes
class_names = ['daisies', 'dandelions', 'roses', 'sunflowers', 'tulips']

# Global variable to count captured images
image_count = 0

def preprocess_image(image_path, input_shape):
    """
    Preprocesses an image for input to the TFLite model:
    - Loads the image from the path.
    - Resizes the image to match the model's input shape.
    - Converts the image to a numpy array and adds a batch dimension.
    """
    img = Image.open(image_path).resize(input_shape[:2])  # Resize the image to match model input size
    img = np.array(img).astype('float32')  # Convert image to numpy array with float32 type
    img = np.expand_dims(img, axis=0)  # Add batch dimension to the image
    return img

def softmax(logits):
    """Compute softmax probabilities from logits."""
    exp_logits = np.exp(logits - np.max(logits))  # Subtract max for numerical stability
    return exp_logits / exp_logits.sum(axis=-1, keepdims=True)

def load_interpreter(model_path, tpu=False):
    """
    Loads the TFLite interpreter.
    If TPU is specified, it loads the Edge TPU delegate.
    """
    if tpu:
        return tflite.Interpreter(
            model_path=model_path,
            experimental_delegates=[tflite.load_delegate('libedgetpu.so.1')]
        )
    else:
        return tflite.Interpreter(model_path=model_path)

def run_inference(interpreter, image_path):
    """
    Runs inference on a single image using the provided interpreter.
    - Preprocesses the image.
    - Runs the model on the image.
    - Returns class probabilities and the most probable class.
    """
    input_details = interpreter.get_input_details()  # Get model input details
    output_details = interpreter.get_output_details()  # Get model output details
    input_shape = input_details[0]['shape'][1:3]  # Get input shape (height, width)

    input_data = preprocess_image(image_path, input_shape)  # Preprocess the image
    interpreter.set_tensor(input_details[0]['index'], input_data)  # Set the input tensor

    interpreter.invoke()  # Run inference

    logits = interpreter.get_tensor(output_details[0]['index'])[0]  # Get output logits
    probabilities = softmax(logits)  # Convert logits to probabilities using softmax

    return probabilities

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

def main():
    """
    Main function to display a live feed, capture images, run inference, and interact with the user.
    """
    global image_count

    # Load the interpreters for CPU and TPU
    cpu_interpreter = load_interpreter(tflite_model_cpu, tpu=False)  # Load CPU interpreter
    cpu_interpreter.allocate_tensors()  # Allocate memory for tensors

    tpu_interpreter = load_interpreter(tflite_model_tpu, tpu=True)  # Load TPU interpreter
    tpu_interpreter.allocate_tensors()  # Allocate memory for tensors

    # Initialize the camera using Picamera2
    picam2 = Picamera2()
    preview_config = picam2.create_preview_configuration()
    picam2.configure(preview_config)
    picam2.start_preview(Preview.QTGL)  # Use QT-based preview (hardware-accelerated)
    picam2.start()

    try:
        while True:
            # Ask the user for input
            print("Type 'Yes' to capture an image, or 'No' to skip.")
            key = input("Capture image? (Yes/No): ").strip().lower()

            if key == "yes":
                # Capture and save the image
                image_count += 1
                image_name = f"camera_image_{image_count}.jpg"
                image_path = os.path.join(image_folder, image_name)
                capture_image_with_picamera2(picam2, image_path)

                # Run inference
                print("Run inference using CPU or TPU? (CPU/TPU): ")
                device = input().strip().lower()
                interpreter = cpu_interpreter if device == "cpu" else tpu_interpreter
                probabilities = run_inference(interpreter, image_path)

                # Display the results
                predicted_class_index = np.argmax(probabilities)
                predicted_class = class_names[predicted_class_index]

                print("Class Probabilities:")
                for cls, prob in zip(class_names, probabilities):
                    print(f"  {cls}: {prob:.4f}")
                print(f"Most Probable Class: {predicted_class}")

            elif key == "no":
                print("Skipping image capture.")

            # Check if the user wants to continue
            print("Do you want to capture another image? (Yes/No): ")
            continue_key = input().strip().lower()
            if continue_key != "yes":
                print("Exiting program.")
                break

    finally:
        # Stop the camera preview
        picam2.stop_preview()
        picam2.stop()

if __name__ == "__main__":
    main()
