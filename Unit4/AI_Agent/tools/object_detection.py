import os
import time
from PIL import Image, ImageDraw
from pycoral.adapters import common, detect
from pycoral.utils.dataset import read_label_file
from pycoral.utils.edgetpu import make_interpreter

from tools.base_tool import Tool


class ObjectDetectionTool(Tool):
    """
    A tool that performs object detection on a given image path using a Coral Edge TPU-based model.

    Usage:
        arguments = {
            "file_path": "path/to/image.jpg"
        }
        success, output_data = ObjectDetectionTool().run(arguments)

    Returns:
        success (bool): Whether detection completed successfully.
        output_data (dict or str):
            If success=True, output_data is a dict:
                {
                    "annotated_image_path": <absolute path to annotated image>,
                    "results": [ { "label": str, "id": int, "score": float, "bbox": {...} }, ... ]
                }
            If success=False, output_data is an error message (str).
    """

    def __init__(self,
                 relative_script=True,
                 model_path="test_data/ssd_mobilenet_v2_coco_quant_postprocess_edgetpu.tflite",
                 labels_path="test_data/coco_labels.txt"):
        """
        Initializes the object detection tool with default model and label paths.
        """

        if relative_script:
            script_dir = os.path.dirname(os.path.realpath(__file__))
            model_path = os.path.join(script_dir, model_path)
            labels_path = os.path.join(script_dir, labels_path)
        
        self.model_path = model_path
        self.labels_path = labels_path

        # Attempt to load the model interpreter here, so we only do it once per tool instance.
        try:
            self.interpreter = make_interpreter(self.model_path)
            self.interpreter.allocate_tensors()
        except Exception as e:
            self.interpreter = None
            exception = f"[ObjectDetectionTool] Error loading model: {e}"
            raise Exception(exception)

        # Attempt to load labels
        try:
            self.labels = read_label_file(self.labels_path)
        except Exception as e:
            self.labels = {}
            exception = f"[ObjectDetectionTool] Error loading labels: {e}"
            raise Exception(exception)
            
        print('Object detection tool initialized')

    def run(self, arguments=None):
        """
        Perform object detection on the specified image.

        Expected 'arguments' dictionary:
            {
                "file_path": "path/to/image.jpg"
            }

        Returns:
            (success, output_data)
        """
        if arguments is None:
            arguments = {}
        image_path = arguments.get("file_path", "").strip()

        # Basic validations
        if not image_path:
            return False, "No 'file_path' provided in arguments."
        if not os.path.exists(image_path):
            return False, f"Image file does not exist: {image_path}"
        if not self.interpreter:
            return False, "Interpreter not loaded. Check model path or logs."

        # Load the image
        try:
            image = Image.open(image_path).convert('RGB')
        except Exception as e:
            return False, f"Error loading image at '{image_path}': {e}"

        # Run detection
        objs = self._run_object_detection(image, threshold=0.4)

        # Build detection results
        results = []
        for obj in objs:
            result = {
                "label": self.labels.get(obj.id, obj.id),
                "id": obj.id,
                "score": obj.score,
                "bbox": {
                    "xmin": obj.bbox.xmin,
                    "ymin": obj.bbox.ymin,
                    "xmax": obj.bbox.xmax,
                    "ymax": obj.bbox.ymax
                }
            }
            results.append(result)

        # Annotate and save the resulting image (in the same directory as the original)
        annotated_image_path = self._annotate_and_save(image, objs, image_path)

        # Return success with the annotation path and detection results
        return True, {
            "annotated_image_path": os.path.abspath(annotated_image_path),
            "results": results
        }

    def _run_object_detection(self, image, threshold=0.4):
        """
        Internally used method to run object detection on 'image' with the loaded interpreter.
        Returns a list of detected objects.
        """
        if not self.interpreter:
            return []

        # Resize image to match model input
        _, scale = common.set_resized_input(
            self.interpreter,
            image.size,
            lambda size: image.resize(size, Image.LANCZOS)
        )
        self.interpreter.invoke()
        objs = detect.get_objects(self.interpreter, threshold, scale)
        return objs

    def _annotate_and_save(self, image, objs, original_image_path):
        """
        Draws bounding boxes and labels on 'image' for each object in 'objs',
        then saves to the same directory as the original image with a
        unique timestamped filename. Returns the path to the annotated image.
        """
        annotated_img = image.copy()
        draw = ImageDraw.Draw(annotated_img)

        for obj in objs:
            bbox = obj.bbox
            draw.rectangle([(bbox.xmin, bbox.ymin),
                            (bbox.xmax, bbox.ymax)],
                           outline='red',
                           width=2)
            label = self.labels.get(obj.id, obj.id)
            text = f"{label}\n{obj.score:.2f}"
            draw.text((bbox.xmin + 5, bbox.ymin + 5),
                      text,
                      fill='red')

        # Use the same directory, with a unique annotated file name
        dir_name = os.path.dirname(original_image_path)
        base_name = os.path.basename(original_image_path)
        name, ext = os.path.splitext(base_name)
        timestamp = int(time.time())
        annotated_name = f"{name}annotated{timestamp}{ext}"
        annotated_path = os.path.join(dir_name, annotated_name)

        annotated_img.save(annotated_path)
        return annotated_path
