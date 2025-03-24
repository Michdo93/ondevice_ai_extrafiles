class Tool:
    """
    A generic base class for all tools. The 'run' method should be overridden
    by derived classes to perform the specific task.
    """
    def run(self, arguments=None):
        """
        Perform the tool's task. The 'arguments' parameter is a dict
        of key-value pairs that the tool may need.

        Returns:
            (success, output_data)
            - success: bool indicating if the task succeeded
            - output_data: can be a string, a file path, or any other result you want
        """
        raise NotImplementedError("Please implement 'run' in your derived class.")
