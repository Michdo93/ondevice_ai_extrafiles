#Hardware trial
import tflite_runtime.interpreter as tflite
import numpy as np
import os
import time
from PIL import Image

# Set paths
tflite_model_cpu = "model.tflite"
tflite_model_tpu = "model_edgetpu.tflite"

# Folder name where the images are stored
image_folder = "test_images"  # Ensure this matches the folder name

# Get the absolute path of the image folder
image_folder_path = os.path.join(os.getcwd(), image_folder)

# Load all images from the folder
images = [os.path.join(image_folder_path, img) for img in os.listdir(image_folder_path) if img.endswith(('.jpg', '.png'))]

# Preprocess function
def preprocess_image(image_path, input_shape):
    img = Image.open(image_path).resize(input_shape[:2])
    img = np.array(img).astype('float32') / 255.0  # Normalize to [0, 1]
    img = np.expand_dims(img, axis=0)  # Add batch dimension
    return img

# Load TFLite model
def load_interpreter(model_path, tpu=False):
    if tpu:
        return tflite.Interpreter(
            model_path=model_path,
            experimental_delegates=[tflite.load_delegate('libedgetpu.so.1')]
        )
    else:
        return tflite.Interpreter(model_path=model_path)

# Run inference
def run_inference(interpreter, images):
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()
    input_shape = input_details[0]['shape'][1:3]
    results = []
    times = []

    for image_path in images:
        input_data = preprocess_image(image_path, input_shape)
        interpreter.set_tensor(input_details[0]['index'], input_data)

        start_time = time.time()
        interpreter.invoke()
        elapsed_time = time.time() - start_time

        output_data = interpreter.get_tensor(output_details[0]['index'])
        results.append((image_path, output_data))
        times.append(elapsed_time)

    return results, times

# Monitor power consumption (optional)
def get_power_metrics():
    try:
        # Example using `vcgencmd` for Raspberry Pi voltage/current
        voltage = os.popen("vcgencmd measure_volts core").read().strip()
        return {"Voltage": voltage}
    except Exception as e:
        return {"Voltage": "Unavailable"}

# Main function
def main():
    # Load interpreters
    cpu_interpreter = load_interpreter(tflite_model_cpu, tpu=False)
    cpu_interpreter.allocate_tensors()

    tpu_interpreter = load_interpreter(tflite_model_tpu, tpu=True)
    tpu_interpreter.allocate_tensors()

    # Run inference without TPU
    print("Running inference without TPU...")
    cpu_results, cpu_times = run_inference(cpu_interpreter, images)

    # Run inference with TPU
    print("Running inference with TPU...")
    tpu_results, tpu_times = run_inference(tpu_interpreter, images)

    # Compare results
    for i, (cpu_result, tpu_result) in enumerate(zip(cpu_results, tpu_results)):
        print(f"\nImage {i + 1}: {cpu_result[0]}")
        print(f"CPU Output: {cpu_result[1]}")
        print(f"TPU Output: {tpu_result[1]}")

    # Compare timings
    print("\nInference Time Comparison:")
    for i, (cpu_time, tpu_time) in enumerate(zip(cpu_times, tpu_times)):
        print(f"Image {i + 1}: CPU={cpu_time:.4f}s, TPU={tpu_time:.4f}s")


if __name__ == "__main__":
    main()