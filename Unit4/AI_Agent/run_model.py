from llama_cpp import Llama

# Define the instruction prompt (same as in your fine-tuning)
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

# Define the dialogue and tool tokens exactly as in training.
B_FUNC = INSTRUCTION_PROMPT
# (E_FUNC is not used in this prompt construction, so we leave it empty.)
E_FUNC = ""
B_INST = "<｜User｜>"        # User dialogue token
E_INST = "<｜Assistant｜>"   # Assistant dialogue token

# Replace with the actual path to your converted GGUF model.
model_path = "DeepSeek-R1-ft-agent-Q4_K_M.gguf"

# Create the Llama instance (using CPU here; adjust n_threads as needed)
llm = Llama(model_path=model_path, n_threads=4)

def generate_response(prompt, max_tokens=100):
    # Generate the model output. The returned value is a dict with a "choices" key.
    output = llm(prompt, max_tokens=max_tokens)
    # Extract the generated text (assuming the first choice is the desired output)
    generated_text = output["choices"][0]["text"]
    return generated_text

if __name__ == "__main__":
    # Sample user instruction
    user_instruction = "Please, capture an image, store it as 'image.png' in 'images' and then run object detection and segment it."
    # Build the prompt exactly as in training:
    # Context = B_INST + B_FUNC + <user instruction> + E_INST + "\n\n"
    prompt = f"{B_INST}{B_FUNC}{user_instruction}{E_INST}\n\n"
    
    print("Prompt:")
    print(prompt)
    print("\nGenerating response...\n")
    
    response = generate_response(prompt, max_tokens=200)
    print("Model Output:")
    print(response)
