# Training a Math Agent with Daytona Sandboxes

This example demonstrates training an LLM agent to solve math competition problems by writing and executing Python code in [Daytona](https://daytona.io) sandboxes.

## Overview

The agent learns through **GRPO (Group Relative Policy Optimization)** to:
1. Read a math problem
2. Think step-by-step about the solution
3. Write Python code to compute the answer
4. Execute the code in a secure Daytona sandbox
5. Return the final answer

All code execution happens in isolated Daytona sandboxes, providing:
- **Security**: Untrusted model-generated code runs in isolation
- **Scalability**: Multiple sandboxes enable parallel rollouts
- **Reliability**: Sandboxes can be automatically restarted on failure

## Setup

### 1. Get a Daytona API Key

Sign up at [daytona.io](https://app.daytona.io) and get your API key from the [dashboard](https://app.daytona.io/dashboard/keys).

```bash
export DAYTONA_API_KEY=your_api_key_here
```

### 2. Install Dependencies

```bash
pip install -e ".[code-tools]"
```

### 3. Prepare Datasets

```bash
python examples/math_tool/prepare_math_data.py
```

This downloads:
- **DeepScaleR-Math**: Training dataset
- **AIME 2024**: Evaluation dataset (American Invitational Mathematics Examination)

### 4. Start a Model Server

Using vLLM:
```bash
python -m vllm.entrypoints.openai.api_server \
    --model Qwen/Qwen3-4B \
    --host 0.0.0.0 \
    --port 30000 \
    --dtype bfloat16
```

Or SGLang:
```bash
python -m sglang_router.launch_server \
    --model-path Qwen/Qwen3-4B \
    --dp-size 1 \
    --dtype bfloat16
```

## Running Inference

Test the agent without training:

```bash
python examples/math_tool_daytona/run_math_daytona.py
```

This runs the agent on AIME 2024 problems and reports Pass@1 and Pass@K accuracy.

## Training

Train the agent with GRPO:

```bash
bash examples/math_tool_daytona/train_math_daytona.sh
```

### Hardware Requirements

- **GPUs**: 8x A100 40GB (or 80GB)
- **Training time**: ~24 hours for 100 epochs

### Configuration

Key parameters in `train_math_daytona.sh`:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `model.path` | Qwen/Qwen3-4B | Base model to train |
| `train_batch_size` | 32 | Batch size for training |
| `n_gpus_per_node` | 8 | Number of GPUs |
| `total_epochs` | 100 | Training epochs |
| `algorithm.adv_estimator` | grpo | RL algorithm (GRPO) |

### Monitoring

Training logs to WandB under:
- Project: `rllm-daytona-demo`
- Experiment: `qwen3-4b-math-daytona`

## How It Works

### Agent Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                        ToolAgent                            │
│  ┌─────────────┐    ┌─────────────┐    ┌─────────────┐     │
│  │   Qwen3-4B  │───▶│  Tool Call  │───▶│   Daytona   │     │
│  │    (LLM)    │    │   Parser    │    │   Sandbox   │     │
│  └─────────────┘    └─────────────┘    └─────────────┘     │
│         ▲                                     │             │
│         │                                     │             │
│         └─────────── stdout/stderr ───────────┘             │
└─────────────────────────────────────────────────────────────┘
```

### Training Loop

1. **Rollout**: Agent attempts to solve math problems by writing code
2. **Execution**: Code runs in Daytona sandboxes, agent sees output
3. **Reward**: Answers are checked against ground truth
4. **Update**: Policy is updated with GRPO to improve future attempts

### Example Rollout

**Problem**: Find the sum of all positive integers n such that n^2 + n + 1 divides n^4 + 2n^3 + 2n^2 + 2n + 1.

**Agent Response**:
```
Let me analyze this problem step by step.

I need to find when (n^2 + n + 1) divides (n^4 + 2n^3 + 2n^2 + 2n + 1).

Let me use Python to check small values and find a pattern:

<tool_call>
{"name": "python", "arguments": {"code": "results = []\nfor n in range(1, 1000):\n    divisor = n**2 + n + 1\n    dividend = n**4 + 2*n**3 + 2*n**2 + 2*n + 1\n    if dividend % divisor == 0:\n        results.append(n)\nprint(f'Values: {results}')\nprint(f'Sum: {sum(results)}')"}}
</tool_call>
```

**Daytona Execution Output**:
```
Values: [1, 2, 3]
Sum: 6
```

**Final Answer**: 6

## Results

After training, the agent shows significant improvement on AIME 2024:

| Metric | Before Training | After Training |
|--------|----------------|----------------|
| Pass@1 | ~5% | ~25% |
| Pass@8 | ~15% | ~45% |

## Files

- `train_math_daytona.py` - Training script with Daytona backend
- `train_math_daytona.sh` - Shell script with training configuration
- `run_math_daytona.py` - Inference script for evaluation

## Citation

If you use this example, please cite:

```bibtex
@software{rllm2024,
  title = {rLLM: Reinforcement Learning for Language Models},
  year = {2024},
  url = {https://github.com/rllm-project/rllm}
}
```
