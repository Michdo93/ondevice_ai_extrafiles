from tools.base_tool import Tool

class RejectActionTool(Tool):
    """
    A tool that indicates an action has been rejected.

    Usage:
        arguments = {
            "message": "Explanation of why we are rejecting this action."
        }
        success, output_data = RejectActionTool().run(arguments)

    Returns:
        success (bool): Always False, since the action was rejected.
        output_data (str): A reason message (either user-provided or a default).
    """
    
    def __init__(self):
        print('Reject action tool initialized')
    def run(self, arguments=None):
        if arguments is None:
            arguments = {}
        message = arguments.get("message", "No reason provided.")

        # Print (or log) the rejection reason
        print("[RejectActionTool] Action was rejected by the agent.")
        print(f"[RejectActionTool] Reason: {message}")

        # Return (False, <reason>) to indicate failure or non-execution
        return False, f"Action rejected by the agent: {message}"
