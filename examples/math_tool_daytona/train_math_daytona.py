"""
Train a math reasoning agent with Daytona sandbox for code execution.

This example demonstrates training an LLM agent to solve math problems by
writing and executing Python code in Daytona sandboxes. The agent learns
through GRPO (Group Relative Policy Optimization) with rewards based on
answer correctness.
"""

from functools import partial

import hydra

from rllm.agents import ToolAgent
from rllm.data.dataset import DatasetRegistry
from rllm.environments.tools.tool_env import ToolEnvironment
from rllm.rewards.reward_fn import math_reward_fn
from rllm.tools.code_tools import PythonInterpreter
from rllm.trainer.agent_trainer import AgentTrainer


def get_daytona_tool_map(n_sandboxes: int = 1):
    """Create a tool map with Daytona-backed Python interpreter.

    Args:
        n_sandboxes: Number of Daytona sandboxes per environment instance.
                     Note: Each environment creates its own tool instance,
                     so total sandboxes = n_sandboxes × num_environments.
    """
    return {
        "python": partial(
            PythonInterpreter,
            backend="daytona",
            n_sandboxes=n_sandboxes,
            description="Execute Python code in a secure Daytona sandbox. Returns stdout/stderr.",
        )
    }


@hydra.main(config_path="pkg://rllm.trainer.config", config_name="agent_ppo_trainer", version_base=None)
def main(config):
    # Load datasets
    train_dataset = DatasetRegistry.load_dataset("deepscaler_math", "train")
    test_dataset = DatasetRegistry.load_dataset("aime2024", "test")

    # Create Daytona-backed tool map
    # Using 1 sandbox per environment (environments are created per batch item)
    tool_map = get_daytona_tool_map(n_sandboxes=1)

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

    trainer = AgentTrainer(
        agent_class=ToolAgent,
        env_class=ToolEnvironment,
        agent_args=agent_args,
        env_args=env_args,
        config=config,
        train_dataset=train_dataset,
        val_dataset=test_dataset,
    )
    trainer.train()


if __name__ == "__main__":
    main()
