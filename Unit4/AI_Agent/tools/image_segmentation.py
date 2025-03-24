import os
import time
import numpy as np
from PIL import Image

from pycoral.adapters import common, segment
from pycoral.utils.edgetpu import make_interpreter

from tools.base_tool import Tool


class ImageSegmentationTool(Tool):
    """
    A tool that performs semantic segmentation on a given image path using a Coral Edge TPU-based model.

    Usage:
        arguments = {
            "file_path": "path/to/image.jpg"
        }
        success, output_data = ImageSegmentationTool().run(arguments)

    Returns:
        success (bool): Whether segmentation completed successfully.
        output_data (dict or str):
            If success=True, output_data is a dict with:
                {
                  "segmented_image_path": <absolute path to side-by-side segmented image>
                }
            If success=False, output_data is an error message (str).
    """

    def __init__(
        self,
        relative_script=True,
        model_path="test_data/deeplabv3_mnv2_pascal_quant_edgetpu.tflite",
        device=":0"):
        """
        Initializes the segmentation tool with the specified model path.
        If 'relative_script' is True, model_path is interpreted relative to the tool's file location.
        """
        if relative_script:
            script_dir = os.path.dirname(os.path.realpath(__file__))
            model_path = os.path.join(script_dir, model_path)

        self.model_path = model_path
        self.device = device

        # Try to load the model interpreter once
        try:
            self.interpreter = make_interpreter(self.model_path, device=self.device)
            self.interpreter.allocate_tensors()
        except Exception as e:
            self.interpreter = None
            raise Exception(f"[ImageSegmentationTool] Error loading model: {e}")
            
        print('Object detection tool initialized')

    def run(self, arguments=None):
        """
        Perform semantic segmentation on the specified image.

        Expected 'arguments' dict:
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

        # Run semantic segmentation to produce side-by-side output
        try:
            output_image = self._run_semantic_segmentation(image)
        except Exception as e:
            return False, f"Error during segmentation: {e}"

        # Save the segmented image in the same directory as the original
        dir_name = os.path.dirname(image_path)
        base_name = os.path.basename(image_path)
        name, ext = os.path.splitext(base_name)
        timestamp = int(time.time())
        segmented_name = f"{name}segmented{timestamp}{ext}"
        segmented_path = os.path.join(dir_name, segmented_name)

        try:
            output_image.save(segmented_path)
        except Exception as e:
            return False, f"Error saving segmented image: {e}"

        return True, {
            "segmented_image_path": os.path.abspath(segmented_path)
        }

    # -------------------------------------------------------------------------
    # Internal Methods
    # -------------------------------------------------------------------------

    def _run_semantic_segmentation(self, image, keep_aspect_ratio=True):
        """
        Runs semantic segmentation on 'image' with the loaded interpreter,
        returning a side-by-side PIL Image that shows the resized input and
        the segmentation mask.

        The final result is not saved here; it's returned as a PIL image object
        so that the calling function can save it wherever needed.
        """
        if not self.interpreter:
            raise RuntimeError("Interpreter not loaded.")

        # Acquire the model's expected input size
        width, height = common.input_size(self.interpreter)

        # If keep_aspect_ratio=True, we use a helper that preserves aspect ratio
        if keep_aspect_ratio:
            resized_img, _ = common.set_resized_input(
                self.interpreter,
                image.size,
                lambda size: image.resize(size, Image.LANCZOS)
            )
        else:
            resized_img = image.resize((width, height), Image.LANCZOS)
            common.set_input(self.interpreter, resized_img)

        # Invoke the model
        self.interpreter.invoke()

        # Get the segmentation output
        result = segment.get_output(self.interpreter)
        if len(result.shape) == 3:
            result = np.argmax(result, axis=-1)

        # Crop any padding introduced by aspect-ratio resizing
        new_width, new_height = resized_img.size
        result = result[:new_height, :new_width]

        # Convert the label map to a color image
        mask_img = Image.fromarray(self._label_to_color_image(result).astype(np.uint8))

        # Create an output image that concatenates the resized input and the segmentation mask
        output_img = Image.new('RGB', (2 * new_width, new_height))
        output_img.paste(resized_img, (0, 0))
        output_img.paste(mask_img, (new_width, 0))
        return output_img

    def _create_pascal_label_colormap(self):
        """
        Creates a label colormap used in the PASCAL VOC segmentation benchmark.
        """
        colormap = np.zeros((256, 3), dtype=int)
        indices = np.arange(256, dtype=int)
        for shift in reversed(range(8)):
            for channel in range(3):
                colormap[:, channel] |= ((indices >> channel) & 1) << shift
            indices >>= 3
        return colormap

    def _label_to_color_image(self, label):
        """
        Maps a 2D segmentation label array to a color image using the PASCAL VOC colormap.
        """
        if label.ndim != 2:
            raise ValueError('Expected 2-D input label for segmentation.')
        colormap = self._create_pascal_label_colormap()
        if np.max(label) >= len(colormap):
            raise ValueError('Label value too large for colormap.')
        return colormap[label]
