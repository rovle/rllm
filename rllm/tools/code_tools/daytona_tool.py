import os
import threading
from typing import Any

try:
    from daytona import Daytona, DaytonaConfig
except ImportError:
    Daytona = None
    DaytonaConfig = None

from rllm.tools.code_tools.code_tool import CodeTool, CodeToolOutput

DAYTONA_API_KEY = os.environ.get("DAYTONA_API_KEY", None)
DAYTONA_API_URL = os.environ.get("DAYTONA_API_URL", None)


class DaytonaCodeTool(CodeTool):
    """A tool for executing Python code in Daytona sandboxes."""

    def __init__(self, n_sandboxes: int = 1, api_key: str | None = DAYTONA_API_KEY, api_url: str | None = DAYTONA_API_URL):
        if Daytona is None:
            raise ImportError("daytona is not installed. Please install it with `pip install daytona`.")
        assert n_sandboxes > 0, "Number of sandboxes must be greater than 0"
        self.n_sandboxes = n_sandboxes
        self.api_key = api_key
        self.api_url = api_url
        self._init_client()
        self._init_sandbox()
        super().__init__(name="daytona_python", description="A tool that executes python code in a Daytona sandbox and returns standard output/error.")

    def _init_client(self):
        """Initialize the Daytona client."""
        config_kwargs = {}
        if self.api_key:
            config_kwargs["api_key"] = self.api_key
        if self.api_url:
            config_kwargs["api_url"] = self.api_url
        if config_kwargs:
            config = DaytonaConfig(**config_kwargs)
            self.client = Daytona(config)
        else:
            self.client = Daytona()

    def _init_sandbox(self):
        """Initialize multiple sandbox environments."""
        self.sandboxes = []
        self.cur_sandbox_idx = 0
        self._sandbox_lock = threading.Lock()
        for _ in range(self.n_sandboxes):
            sandbox = self.client.create()
            self.sandboxes.append(sandbox)

    def _kill_sandbox(self):
        """Clean up all sandbox resources."""
        for sandbox in self.sandboxes:
            try:
                sandbox.delete()
            except Exception as e:
                print(f"Error deleting sandbox: {e}")
        self.sandboxes = []

    def _restart_sandbox(self, id: int = 0) -> Any:
        """Restart a sandbox and return a new one."""
        previous_sandbox = self.sandboxes[id]
        try:
            previous_sandbox.delete()
        except Exception:
            pass
        sandbox = self.client.create()
        self.sandboxes[id] = sandbox
        return sandbox

    def forward(self, code: str, timeout: int = 20, **kwargs) -> CodeToolOutput:
        """
        Execute Python code in one of the sandboxes using round-robin distribution.

        Args:
            code: Python code to execute
            timeout: Maximum execution time in seconds
            **kwargs: Additional parameters including id, max_retries

        Returns:
            CodeToolOutput containing execution results, stdout, and stderr
        """
        id = kwargs.get("id", None)
        max_retries = kwargs.get("max_retries", 3)

        # Thread-safe sandbox selection
        with self._sandbox_lock:
            if id is not None:
                self.cur_sandbox_idx = id % self.n_sandboxes
            else:
                # Round-robin distribution
                self.cur_sandbox_idx = (self.cur_sandbox_idx + 1) % self.n_sandboxes
            sandbox = self.sandboxes[self.cur_sandbox_idx]

        while max_retries > 0:
            try:
                result = sandbox.code_interpreter.run_code(code, timeout=timeout)
                break
            except Exception:
                max_retries -= 1
                if max_retries == 0:
                    self._restart_sandbox(self.cur_sandbox_idx)
                    return CodeToolOutput(name=self.name or "daytona_python", error="Sandbox error, please try again.")

        # Map ExecutionResult to CodeToolOutput
        stdout = result.stdout if result.stdout else None
        stderr = result.stderr if result.stderr else None
        error = None

        if result.error:
            error = f"{result.error.name}: {result.error.value}"
            if result.error.traceback:
                stderr = result.error.traceback if not stderr else f"{stderr}\n{result.error.traceback}"

        return CodeToolOutput(name=self.name or "daytona_python", stdout=stdout, stderr=stderr, error=error)

    @property
    def json(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": {
                    "type": "object",
                    "properties": {
                        "code": {
                            "type": "string",
                            "description": "Python code to execute in a Daytona sandbox environment.",
                        }
                    },
                    "required": ["code"],
                },
            },
        }


if __name__ == "__main__":
    from pprint import pprint

    interpreter = DaytonaCodeTool()
    pprint(interpreter("print('Hello, world!')\nprint('Run run run.')\nimport math\nmath.sqrt(4)\nmath.sqrt(3)"))

    # Test error handling
    pprint(interpreter("raise ValueError('Test error')"))

    # Clean up
    interpreter._kill_sandbox()
