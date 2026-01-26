import ast
import os
from typing import Any

try:
    from daytona import Daytona, DaytonaConfig
except ImportError:
    Daytona = None
    DaytonaConfig = None

from rllm.tools.code_tools.code_tool import CodeTool, CodeToolOutput

DAYTONA_API_KEY = os.environ.get("DAYTONA_API_KEY", None)
DAYTONA_API_URL = os.environ.get("DAYTONA_API_URL", None)


def ensure_print_result(code: str) -> str:
    """
    Convert the last expression to a print statement for stdout capture.

    Daytona's SDK only captures stdout/stderr, not expression return values.
    This function transforms a trailing expression like `result` into
    `print(repr(result))` so the value appears in stdout.

    Args:
        code: Python code to process

    Returns:
        Modified code with the last expression wrapped in print(repr(...))
    """
    if not code.strip():
        return code
    try:
        tree = ast.parse(code)
        body = tree.body
        # If the last statement is a bare expression, wrap it in print(repr(...))
        if body and isinstance(body[-1], ast.Expr):
            expr_value = body[-1].value
            # Create print(repr(expr_value)) to capture the result
            print_call = ast.Expr(
                value=ast.Call(
                    func=ast.Name(id="print", ctx=ast.Load()),
                    args=[
                        ast.Call(
                            func=ast.Name(id="repr", ctx=ast.Load()),
                            args=[expr_value],
                            keywords=[],
                        )
                    ],
                    keywords=[],
                )
            )
            body[-1] = print_call
            ast.fix_missing_locations(tree)
        return ast.unparse(tree)
    except SyntaxError:
        return code
    except Exception:
        # If anything goes wrong, return original code
        return code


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

        if id is not None:
            self.cur_sandbox_idx = id % self.n_sandboxes
        else:
            # Round-robin distribution
            self.cur_sandbox_idx = (self.cur_sandbox_idx + 1) % self.n_sandboxes
        sandbox = self.sandboxes[self.cur_sandbox_idx]

        # Preprocess code to print the last expression's value
        processed_code = ensure_print_result(code)

        while max_retries > 0:
            try:
                result = sandbox.code_interpreter.run_code(processed_code, timeout=timeout)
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

        return CodeToolOutput(name=self.name or "daytona_python", stdout=stdout, stderr=stderr, error=error, output=stdout)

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

    # Test expression result capture (the fix!)
    print("Test 1: Expression result")
    pprint(interpreter("r = 100\nresult = 4 * r * 2 - 4\nresult"))

    # Test with print statements
    print("\nTest 2: Print statements")
    pprint(interpreter("print('Hello, world!')\nprint('Run run run.')\nimport math\nmath.sqrt(4)\nmath.sqrt(3)"))

    # Test error handling
    print("\nTest 3: Error handling")
    pprint(interpreter("raise ValueError('Test error')"))

    # Clean up
    interpreter._kill_sandbox()
