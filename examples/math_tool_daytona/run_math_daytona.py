"""
Run inference with a math reasoning agent using Daytona sandbox for code execution.

This script demonstrates running an LLM agent that solves math problems by
writing and executing Python code in Daytona sandboxes. It evaluates the
agent on the AIME 2024 dataset and computes Pass@K metrics.

Prerequisites:
1. Set DAYTONA_API_KEY environment variable
2. Start a vLLM or SGLang server with your model
3. Prepare datasets: python examples/math_tool/prepare_math_data.py

Usage:
    python examples/math_tool_daytona/run_math_daytona.py
"""

import asyncio
import os
from functools import partial

from transformers import AutoTokenizer

from rllm.agents import ToolAgent
from rllm.data.dataset import DatasetRegistry
from rllm.engine.agent_execution_engine import AgentExecutionEngine
from rllm.environments.tools.tool_env import ToolEnvironment
from rllm.rewards.reward_fn import math_reward_fn
from rllm.tools.code_tools import PythonInterpreter
from rllm.utils import compute_pass_at_k


def get_daytona_tool_map(n_sandboxes: int = 8):
    """Create a tool map with Daytona-backed Python interpreter.

    Args:
        n_sandboxes: Number of Daytona sandboxes for parallel execution.
    """
    return {
        "python": partial(
            PythonInterpreter,
            backend="daytona",
            n_sandboxes=n_sandboxes,
            description="Execute Python code in a secure Daytona sandbox. Returns stdout/stderr.",
        )
    }


if __name__ == "__main__":
    # Check for Daytona API key
    if not os.environ.get("DAYTONA_API_KEY"):
        print("Warning: DAYTONA_API_KEY not set. Get your key from https://app.daytona.io/dashboard/keys")

    os.environ["TOKENIZERS_PARALLELISM"] = "true"

    # Configuration
    n_parallel_agents = 64
    n_sandboxes = 8  # Number of Daytona sandboxes for parallel code execution
    model_name = "Qwen/Qwen3-4B"
    base_url = "http://localhost:30000/v1"

    print(f"Using model: {model_name}")
    print(f"Using {n_sandboxes} Daytona sandboxes for code execution")
    print(f"Running {n_parallel_agents} parallel agents")

    tokenizer = AutoTokenizer.from_pretrained(model_name)

    # Create Daytona-backed tool map
    tool_map = get_daytona_tool_map(n_sandboxes=n_sandboxes)

    agent_args = {
        "tool_map": tool_map,
        "parser_name": "qwen",
        "system_prompt": (
            "You are a math assistant that solves problems by writing Python code. "
            "Think step by step, then write Python code to compute the answer. "
            "Use the python tool to execute your code and get the result."
        ),
    }

    env_args = {
        "tool_map": tool_map,
        "reward_fn": math_reward_fn,
    }

    sampling_params = {"temperature": 0.6, "top_p": 0.95, "model": model_name}

    engine = AgentExecutionEngine(
        agent_class=ToolAgent,
        agent_args=agent_args,
        env_class=ToolEnvironment,
        env_args=env_args,
        engine_name="openai",
        rollout_engine_args={"base_url": base_url, "api_key": "None"},
        tokenizer=tokenizer,
        sampling_params=sampling_params,
        max_response_length=16384,
        max_prompt_length=2048,
        n_parallel_agents=n_parallel_agents,
    )

    # Load test dataset
    test_dataset = DatasetRegistry.load_dataset("aime2024", "test")
    if test_dataset is None:
        print("Dataset not found, preparing dataset...")
        import sys
        sys.path.insert(0, "examples/math_tool")
        from prepare_math_data import prepare_math_data
        _, test_dataset = prepare_math_data()

    # Repeat each problem for Pass@K evaluation
    tasks = test_dataset.repeat(n=8)

    print(f"\nRunning evaluation on {len(test_dataset)} problems (x8 for Pass@K)...")
    print("Each problem will be solved by writing and executing Python code in Daytona sandboxes.\n")

    results = asyncio.run(engine.execute_tasks(tasks))
    compute_pass_at_k(results)
