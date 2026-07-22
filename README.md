# LLM Reasoning Fine-tuning with GRPO and LoRA

Fine-tuning a Large Language Model to improve mathematical reasoning in Vietnamese using **GRPO (Group Relative Policy Optimization)** and **LoRA (Low-Rank Adaptation)**.

The project fine-tunes **Llama 3.2 3B Instruct** on Vietnamese mathematical reasoning data. Instead of training the model only to predict the final answer, the model is optimized to produce a structured reasoning process before generating the final solution.

---

## Overview

Large Language Models can often generate the correct final answer without consistently following a structured reasoning process.

This project aims to improve the model's reasoning behavior by combining:

- **GRPO** for reinforcement learning-based optimization
- **LoRA** for parameter-efficient fine-tuning
- **Custom reward functions** for reasoning format and answer correctness
- **vLLM** for fast generation and efficient inference

The trained model is encouraged to generate responses in the following format:

```text
<thinking>
Step-by-step reasoning process
</thinking>

<SOLUTION>
Final answer
</SOLUTION>