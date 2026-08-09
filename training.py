import json
import math
import re
import torch

from datasets import Dataset, load_dataset
from unsloth import FastLanguageModel
from trl import GRPOConfig, GRPOTrainer


MODEL_NAME = "unsloth/Llama-3.2-1B-Instruct-bnb-4bit"
DATASET_NAME = "5CD-AI/Vietnamese-meta-math-MetaMathQA-40K-gg-translated"

TRAIN_SIZE = 600
EVAL_SIZE = 100
DATA_SEED = 3407

MAX_SEQ_LENGTH = 1024
MAX_PROMPT_LENGTH = 512
MAX_COMPLETION_LENGTH = 256

LORA_RANK = 16
MAX_STEPS = 250

LORA_PATH = "saved_grpo_lora"
RUN_CONFIG_PATH = "run_config.json"

reasoning_start = "<thinking>"
reasoning_end = "</thinking>"
solution_start = "<answer>"
solution_end = "</answer>"

system_prompt = f"""You are given a math problem.
Reason about the problem carefully.
Place your reasoning between {reasoning_start} and {reasoning_end}.
Then provide only the final answer between {solution_start} and {solution_end}."""

ground_truth_pattern = re.compile(
    r"(đáp án là:|đáp án là :|câu trả lời là:|câu trả lời là :)\s*(.*)",
    re.IGNORECASE,
)


def load_training_dataset():
    dataset = load_dataset(DATASET_NAME, split="train")

    rows = []
    for item in dataset:
        response = item["response_vi"].strip().lower()
        match = ground_truth_pattern.search(response)

        if match:
            rows.append({
                "question": item["query_vi"],
                "answer": match.group(2).strip(),
            })

    dataset = Dataset.from_list(rows).shuffle(seed=DATA_SEED)

    if len(dataset) < TRAIN_SIZE + EVAL_SIZE:
        raise ValueError(
            f"Need at least {TRAIN_SIZE + EVAL_SIZE} usable examples, "
            f"but found only {len(dataset)}."
        )

    train_raw = dataset.select(range(TRAIN_SIZE))

    train_dataset = train_raw.map(
        lambda x: {
            "prompt": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": x["question"]},
            ],
            "answer": x["answer"],
        }
    )

    return train_dataset


match_format = re.compile(
    rf"^\s*"
    rf"{reasoning_start}.+?{reasoning_end}.*?"
    rf"{solution_start}(.+?){solution_end}"
    rf"\s*$",
    flags=re.MULTILINE | re.DOTALL,
)

match_numbers = re.compile(
    solution_start + r".*?(-?[\d\.\,]{1,})",
    flags=re.MULTILINE | re.DOTALL,
)


def match_format_exactly(completions, **kwargs):
    scores = []
    for completion in completions:
        response = completion[0]["content"]
        scores.append(3.0 if match_format.search(response) is not None else 0.0)
    return scores


def match_format_approximately(completions, **kwargs):
    scores = []
    for completion in completions:
        response = completion[0]["content"]

        score = 0.0
        score += 0.5 if response.count(reasoning_start) == 1 else -1.0
        score += 0.5 if response.count(reasoning_end) == 1 else -1.0
        score += 0.5 if response.count(solution_start) == 1 else -1.0
        score += 0.5 if response.count(solution_end) == 1 else -1.0

        scores.append(score)

    return scores


def check_answer(prompts, completions, answer, **kwargs):
    responses = [completion[0]["content"] for completion in completions]

    extracted = [
        match.group(1).strip() if (match := match_format.search(response)) else None
        for response in responses
    ]

    scores = []

    for prediction, target in zip(extracted, answer):
        if prediction is None:
            scores.append(0.0)
        elif prediction == target:
            scores.append(3.0)
        elif prediction.strip() == target.strip():
            scores.append(1.5)
        else:
            scores.append(-1.5)

    return scores


def check_numbers(prompts, completions, answer, **kwargs):
    responses = [completion[0]["content"] for completion in completions]

    extracted = [
        match.group(1) if (match := match_numbers.search(response)) else None
        for response in responses
    ]

    scores = []

    for prediction, target in zip(extracted, answer):
        if prediction is None:
            scores.append(0.0)
            continue

        try:
            pred_value = float(prediction.strip().replace(",", ""))
            target_value = float(target.strip().replace(",", ""))

            is_correct = math.isclose(
                pred_value,
                target_value,
                rel_tol=1e-6,
                abs_tol=1e-6,
            )

            scores.append(1.5 if is_correct else -0.5)

        except Exception:
            scores.append(0.0)

    return scores


def main():
    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA GPU was not detected. In Colab, enable a GPU runtime first."
        )

    print("GPU:", torch.cuda.get_device_name(0))
    print(
        "VRAM:",
        round(torch.cuda.get_device_properties(0).total_memory / 1024**3, 2),
        "GB",
    )

    train_dataset = load_training_dataset()

    print("Training examples:", len(train_dataset))
    print("Reserved held-out examples for evaluation:", EVAL_SIZE)

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=MODEL_NAME,
        max_seq_length=MAX_SEQ_LENGTH,
        load_in_4bit=True,
        fast_inference=True,
        max_lora_rank=LORA_RANK,
        gpu_memory_utilization=0.35,
        enforce_eager=True,
    )

    model = FastLanguageModel.get_peft_model(
        model,
        r=LORA_RANK,
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
        lora_alpha=LORA_RANK,
        lora_dropout=0,
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=DATA_SEED,
    )

    torch.cuda.empty_cache()

    training_args = GRPOConfig(
        learning_rate=5e-6,
        weight_decay=0.01,
        warmup_ratio=0.05,
        lr_scheduler_type="cosine",
        optim="adamw_8bit",

        per_device_train_batch_size=2,
        gradient_accumulation_steps=1,
        num_generations=2,

        max_prompt_length=MAX_PROMPT_LENGTH,
        max_completion_length=MAX_COMPLETION_LENGTH,

        max_steps=MAX_STEPS,
        logging_steps=5,
        save_strategy="no",

        max_grad_norm=0.1,
        report_to="none",
        output_dir="grpo_outputs",

        temperature=0.9,
        top_p=0.95,
    )

    trainer = GRPOTrainer(
        model=model,
        processing_class=tokenizer,
        reward_funcs=[
            match_format_exactly,
            match_format_approximately,
            check_answer,
            check_numbers,
        ],
        args=training_args,
        train_dataset=train_dataset,
    )

    print("\nStarting GRPO training...")
    trainer.train()

    print("\nSaving LoRA adapter...")
    model.save_lora(LORA_PATH)

    run_config = {
        "model_name": MODEL_NAME,
        "dataset_name": DATASET_NAME,
        "train_size": TRAIN_SIZE,
        "eval_size": EVAL_SIZE,
        "data_seed": DATA_SEED,
        "max_seq_length": MAX_SEQ_LENGTH,
        "max_prompt_length": MAX_PROMPT_LENGTH,
        "max_completion_length": MAX_COMPLETION_LENGTH,
        "lora_rank": LORA_RANK,
        "max_steps": MAX_STEPS,
        "lora_path": LORA_PATH,
    }

    with open(RUN_CONFIG_PATH, "w", encoding="utf-8") as f:
        json.dump(run_config, f, ensure_ascii=False, indent=2)

    print(f"Saved LoRA adapter to: {LORA_PATH}")
    print(f"Saved run configuration to: {RUN_CONFIG_PATH}")


if __name__ == "__main__":
    main()
