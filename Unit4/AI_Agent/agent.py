import json
from llama_cpp import Llama
# Import your tools
from tools.capture_image import CaptureImageTool
from tools.object_detection import ObjectDetectionTool
from tools.image_segmentation import ImageSegmentationTool
from tools.reject_action import RejectActionTool

# =============================================================================
# LLM Configuration
# =============================================================================

# Define the instruction prompt (same as in the fine-tuning)
INSTRUCTION_PROMPT = """
You are a helpful assistant that outputs a valid JSON response to execute tasks. You have the following functions available:

    "1. capture_image.py: Captures an image. Takes an optional argument 'file_path'.\n"
    "2. object_detection.py: Processes an image. Requires argument 'file_path'.\n"
    "3. image_segmentation.py: Processes an image. Requires argument 'file_path'.\n"
    "4. reject_action.py: Use this when the requested action is not supported. Takes the optional argument 'message' where you explain the rejection.\n"

Do not include any extra text. The JSON response should follow this structure:

    {
      "steps": [
        {
          "script_name": "<first_function>",
          "arguments": {
            "argument_1": "value_1",
            ...
          }
        },
        {
          "script_name": "<second_function>",
          "arguments": {
            "argument_1": "value_1",
            ...
          }
        },
        ...
      ]
    }
"""

# Dialogue tokens exactly as in training
B_FUNC = INSTRUCTION_PROMPT
E_FUNC = ""  # Not used in the prompt construction
B_INST = "<｜User｜>"
E_INST = "<｜Assistant｜>"

# Replace with the actual path to your converted GGUF model
MODEL_PATH = "DeepSeek-R1-ft-agent-Q4_K_M.gguf"

# Create the Llama instance (using CPU here; adjust n_threads as needed)
llm = Llama(model_path=MODEL_PATH, n_threads=4, verbose=False)

# Dictionary mapping script names (from the JSON) to tool instances

try:
	TOOLS = {
		"capture_image.py": CaptureImageTool(),
		"object_detection.py": ObjectDetectionTool(),
		"image_segmentation.py": ImageSegmentationTool(),
		"reject_action.py": RejectActionTool()
	}
except Exception as e:
	error = f'Error while initializing tools: {e}'
	print(error)
	raise Exception(error)

# A list of script names if you want to show them in a 'list' command.
AVAILABLE_SCRIPTS = list(TOOLS.keys())

# =============================================================================
# Core Functions
# =============================================================================

def generate_response(user_instruction, max_tokens=512):
    """
    Build the prompt in the same format used during training and generate a response.
    
    Returns:
        The raw text output from the model (which should be JSON).
    """
    prompt = f"{B_INST}{B_FUNC}{user_instruction}{E_INST}\n\n"
    output = llm(prompt, max_tokens=max_tokens)
    
    # The model returns a dict with a 'choices' key
    text = output["choices"][0]["text"]
    return text

def parse_and_execute(json_text):
    """
    Given a JSON text that describes steps, parse it and execute each step in sequence.
    Each step has 'script_name' and 'arguments'.

    Handles the special placeholder "<CAPTURED_IMAGE_FILE>" so that subsequent steps
    can reuse the actual file path returned by capture_image.py.

    If any step fails or the JSON is invalid, print an error and return False.
    Otherwise, return True when completed successfully.
    """
    try:
        plan = json.loads(json_text)
    except json.JSONDecodeError:
        print("Error: Invalid JSON. Please try a clearer request.")
        return False

    # Check basic structure: we expect { "steps": [ ... ] }
    if "steps" not in plan or not isinstance(plan["steps"], list):
        print("Error: JSON does not contain a valid 'steps' list.")
        return False

    # Variable to hold the last captured file path (returned by capture_image.py)
    last_captured_file = None

    for idx, step in enumerate(plan["steps"]):
        if "script_name" not in step or "arguments" not in step:
            print(f"Error: Step {idx+1} is missing 'script_name' or 'arguments'.")
            return False

        script_name = step["script_name"]
        arguments = step["arguments"]

        # If the user used the placeholder "<CAPTURED_IMAGE_FILE>", replace it with
        # the last_captured_file from the capture_image.py step (if available).
        if "file_path" in arguments:
            if arguments["file_path"] == "<CAPTURED_IMAGE_FILE>":
                if last_captured_file:
                    arguments["file_path"] = last_captured_file
                else:
                    # There's a placeholder but no captured file to substitute
                    print("Error: Placeholder <CAPTURED_IMAGE_FILE> found, but no previous capture_image.py step.")
                    return False

        # Look up the matching tool
        if script_name not in TOOLS:
            print(f"Error: Script '{script_name}' is not recognized or supported.")
            return False

        tool = TOOLS[script_name]

        print(f"\n=== Executing Step {idx+1} ===")
        print(f"Tool (script): {script_name}")
        print(f"Arguments: {arguments}")

        # Execute the tool
        success, result = tool.run(arguments)
        if success:
            print(f"Tool Output:\n{result}")

            # If this step was a capture_image.py, store the returned path
            if script_name == "capture_image.py":
                # result should be the path of the captured image
                if isinstance(result, str):
                    last_captured_file = result
                else:
                    print("Warning: capture_image.py returned a non-string result. Placeholder might fail.")
        else:
            print(f"Tool reported failure: {result}")
            return False

    return True


def show_help():
    """
    Print the help message describing how to use this agent.
    """
    print("\n============================ HELP ============================")
    print("Type a request in plain English to ask the model to do a task.")
    print("Alternatively, you can use the commands:")
    print("  help   -> Show this help message.")
    print("  list   -> List available scripts that can be called.")
    print("  exit   -> Exit this program.")
    print("=============================================================\n")

def list_scripts():
    """
    Print the list of available scripts that the agent can call.
    """
    print("\nAvailable scripts:")
    for script in AVAILABLE_SCRIPTS:
        print(f"  - {script}")
    print()

# =============================================================================
# Main Execution Loop
# =============================================================================

def main():
    print(f"\n{'#'*50}\n{'#'*50}\n")
    print("Welcome to the JSON Task Agent!")
    print("Type 'help' for instructions, or 'exit' to quit.\n")

    while True:
        user_input = input("Make a request or type a command ('help', 'list', 'exit'): ").strip()
        if not user_input:
            continue
        
        command = user_input.lower()
        if command == "exit":
            print("Exiting... Goodbye!")
            break
        elif command == "help":
            show_help()
        elif command == "list":
            list_scripts()
        else:
            print("\nGenerating JSON plan from your request...")
            response = generate_response(user_input)
            print(f"\nModel Output:\n{response}")

            print("\nParsing and executing the plan...")
            success = parse_and_execute(response)
            if not success:
                print("\nFailed to execute the plan. Please try again or refine your request.\n")
            else:
                print("\nPlan executed successfully!\n")



if __name__ == "__main__":
    main()
