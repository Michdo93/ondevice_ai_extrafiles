import tflite_runtime.interpreter as tflite
import numpy as np
import os
import time
from PIL import Image

# Set paths for the TFLite models
tflite_model_cpu = "model.tflite"  # Path to the model for CPU inference
tflite_model_tpu = "model_edgetpu.tflite"  # Path to the model for TPU inference

# Folder where images are stored (ensure this path is correct)
image_folder = "test_images"  # Folder containing the images to classify

# Get the absolute path of the image folder
image_folder_path = os.path.join(os.getcwd(), image_folder)

# Load all images from the folder, supporting JPG, PNG formats
images = [os.path.join(image_folder_path, img) for img in os.listdir(image_folder_path) if img.endswith(('.jpg', '.png'))]

# Define class names corresponding to the model output classes
class_names = ['daisies', 'dandelions', 'roses', 'sunflowers', 'tulips']

# Preprocess function: resize and convert image to numpy array, adding batch dimension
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

# Load TFLite model interpreter for either CPU or TPU
def load_interpreter(model_path, tpu=False):
    """
    Loads the TFLite interpreter.
    If TPU is specified, it loads the Edge TPU delegate.
    """
    if tpu:
        return tflite.Interpreter(
            model_path=model_path,
            experimental_delegates=[tflite.load_delegate('libedgetpu.so.1')]  # Delegate for TPU inference
        )
    else:
        return tflite.Interpreter(model_path=model_path)  # Load for CPU inference

# Run inference on the given images
def run_inference(interpreter, images):
    """
    Runs inference on a set of images using the provided interpreter.
    - Preprocesses the images.
    - Runs the model on each image.
    - Records inference time and output.
    """
    input_details = interpreter.get_input_details()  # Get model input details
    output_details = interpreter.get_output_details()  # Get model output details
    input_shape = input_details[0]['shape'][1:3]  # Get input shape (height, width)
    
    results = []  # List to store results (image path and model output)
    times = []  # List to store the inference time for each image

    # Process each image
    for image_path in images:
        input_data = preprocess_image(image_path, input_shape)  # Preprocess the image
        interpreter.set_tensor(input_details[0]['index'], input_data)  # Set the input tensor

        start_time = time.time()  # Record start time for inference
        interpreter.invoke()  # Run inference
        elapsed_time = time.time() - start_time  # Calculate elapsed time for inference

        output_data = interpreter.get_tensor(output_details[0]['index'])  # Get output data
        results.append((image_path, output_data))  # Store the result
        times.append(elapsed_time)  # Store the inference time

    return results, times  # Return results and times for each image



# Main function to run the trials
def main():
    """
    Main function that:
    - Loads both CPU and TPU interpreters.
    - Runs inference on the images.
    - Compares the results and inference times for both CPU and TPU.
    """
    # Load the interpreters for CPU and TPU
    cpu_interpreter = load_interpreter(tflite_model_cpu, tpu=False)  # Load CPU interpreter
    cpu_interpreter.allocate_tensors()  # Allocate memory for tensors

    tpu_interpreter = load_interpreter(tflite_model_tpu, tpu=True)  # Load TPU interpreter
    tpu_interpreter.allocate_tensors()  # Allocate memory for tensors

    # Run inference with CPU
    print("Running inference without TPU...")
    cpu_results, cpu_times = run_inference(cpu_interpreter, images)

    # Run inference with TPU
    print("Running inference with TPU...")
    tpu_results, tpu_times = run_inference(tpu_interpreter, images)

    # Compare results for each image from CPU and TPU
    for i, (cpu_result, tpu_result) in enumerate(zip(cpu_results, tpu_results)):
        cpu_image, cpu_output = cpu_result
        tpu_image, tpu_output = tpu_result

        # Get class predictions from the output
        cpu_label_index = np.argmax(cpu_output)
        tpu_label_index = np.argmax(tpu_output)

        print(f"\nImage {i + 1}: {cpu_image}")
        print(f"CPU Output: {cpu_output}")
        print(f"CPU Prediction: {class_names[cpu_label_index]}")  # Print CPU prediction
        print(f"TPU Output: {tpu_output}")
        print(f"TPU Prediction: {class_names[tpu_label_index]}")  # Print TPU prediction

    # Compare and print inference times for CPU and TPU
    print("\nInference Time Comparison:")
    for i, (cpu_time, tpu_time) in enumerate(zip(cpu_times, tpu_times)):
        print(f"Image {i + 1}: CPU={cpu_time:.4f}s, TPU={tpu_time:.4f}s")

    # Calculate total inference times
    cpu_total_time = sum(cpu_times)
    tpu_total_time = sum(tpu_times)

    print(f"\nTotal CPU time: {cpu_total_time:.4f}s")
    print(f"Total TPU time: {tpu_total_time:.4f}s")
    
if __name__ == "__main__":
    main()  # Run the main function