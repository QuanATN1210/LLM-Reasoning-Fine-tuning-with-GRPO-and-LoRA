import json
import math
import os
import re
import torch

from datasets import Dataset, load_dataset
from unsloth import FastLanguageModel
from vllm import SamplingParams


RUN_CONFIG_PATH = "run_config.json"

DEFAULT_CONFIG = {
    "model_name": "unsloth/Llama-3.2-1B-Instruct-bnb-4bit",
    "dataset_name": "5CD-AI/Vietnamese-meta-math-MetaMathQA-40K-gg-translated",
    "train_size": 600,
    "eval_size": 100,
    "data_seed": 3407,
    "max_seq_length": 1024,
    "max_prompt_length": 512,
    "max_completion_length": 256,
    "lora_rank": 16,
    "lora_path": "saved_grpo_lora",
}


def load_run_config():
    if os.path.exists(RUN_CONFIG_PATH):
        with open(RUN_CONFIG_PATH, "r", encoding="utf-8") as f:
            config = json.load(f)

        print(f"Loaded configuration from {RUN_CONFIG_PATH}")
        return config

    print(
        f"{RUN_CONFIG_PATH} was not found. "
        "Using the default configuration."
    )
    return DEFAULT_CONFIG.copy()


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

answer_tag_pattern = re.compile(
    r"<answer>\s*(.*?)\s*</answer>",
    flags=re.IGNORECASE | re.MULTILINE | re.DOTALL,
)

number_pattern = re.compile(r"-?\d+(?:,\d{3})*(?:\.\d+)?")


def load_eval_dataset(config):
    dataset = load_dataset(config["dataset_name"], split="train")

    rows = []

    for item in dataset:
        response = item["response_vi"].strip().lower()
        match = ground_truth_pattern.search(response)

        if match:
            rows.append({
                "question": item["query_vi"],
                "answer": match.group(2).strip(),
            })

    dataset = Dataset.from_list(rows).shuffle(seed=config["data_seed"])

    start = config["train_size"]
    end = start + config["eval_size"]

    if len(dataset) < end:
        raise ValueError(
            f"Need at least {end} usable examples, "
            f"but found only {len(dataset)}."
        )

    return dataset.select(range(start, end))


def extract_final_answer(text):
    tag_match = answer_tag_pattern.search(text)

    if tag_match:
        return tag_match.group(1).strip()

    numbers = number_pattern.findall(text)

    if numbers:
        return numbers[-1].strip()

    return None


def normalize_answer(value):
    if value is None:
        return None

    return value.strip().lower().replace(",", "")


def answers_equal(prediction, target):
    pred = normalize_answer(prediction)
    gold = normalize_answer(target)

    if pred is None:
        return False

    if pred == gold:
        return True

    try:
        return math.isclose(
            float(pred),
            float(gold),
            rel_tol=1e-6,
            abs_tol=1e-6,
        )

    except Exception:
        return False


def build_prompts(eval_dataset, tokenizer):
    prompts = []

    for item in eval_dataset:
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": item["question"]},
        ]

        prompt = tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=False,
        )

        prompts.append(prompt)

    return prompts


def generate_responses(
    model,
    prompts,
    max_completion_length,
    lora_request=None,
    batch_size=8,
):
    sampling_params = SamplingParams(
        temperature=0.0,
        max_tokens=max_completion_length,
    )

    responses = []

    for start in range(0, len(prompts), batch_size):
        batch = prompts[start : start + batch_size]

        outputs = model.fast_generate(
            batch,
            sampling_params=sampling_params,
            lora_request=lora_request,
        )

        responses.extend(
            [output.outputs[0].text for output in outputs]
        )

    return responses


def score_accuracy(eval_dataset, responses):
    correct = 0
    rows = []

    for item, response in zip(eval_dataset, responses):
        prediction = extract_final_answer(response)

        is_correct = answers_equal(
            prediction,
            item["answer"],
        )

        correct += int(is_correct)

        rows.append({
            "question": item["question"],
            "ground_truth": item["answer"],
            "prediction": prediction,
            "correct": is_correct,
            "response": response,
        })

    accuracy = correct / len(eval_dataset)

    return accuracy, correct, rows


def main():
    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA GPU was not detected. In Colab, enable a GPU runtime first."
        )

    config = load_run_config()

    print("GPU:", torch.cuda.get_device_name(0))

    eval_dataset = load_eval_dataset(config)

    print("Held-out evaluation examples:", len(eval_dataset))

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=config["model_name"],
        max_seq_length=config["max_seq_length"],
        load_in_4bit=True,
        fast_inference=True,
        max_lora_rank=config["lora_rank"],
        gpu_memory_utilization=0.35,
        enforce_eager=True,
    )

    model = FastLanguageModel.get_peft_model(
        model,
        r=config["lora_rank"],
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
        lora_alpha=config["lora_rank"],
        lora_dropout=0,
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=config["data_seed"],
    )

    prompts = build_prompts(eval_dataset, tokenizer)

    print("\nEvaluating BASE model...")

    base_responses = generate_responses(
        model=model,
        prompts=prompts,
        max_completion_length=config["max_completion_length"],
        lora_request=None,
    )

    base_accuracy, base_correct, base_rows = score_accuracy(
        eval_dataset,
        base_responses,
    )

    if not os.path.exists(config["lora_path"]):
        raise FileNotFoundError(
            f"LoRA adapter was not found at '{config['lora_path']}'. "
            "Run training.py first."
        )

    print("\nEvaluating GRPO + LoRA model...")

    lora_request = model.load_lora(config["lora_path"])

    trained_responses = generate_responses(
        model=model,
        prompts=prompts,
        max_completion_length=config["max_completion_length"],
        lora_request=lora_request,
    )

    trained_accuracy, trained_correct, trained_rows = score_accuracy(
        eval_dataset,
        trained_responses,
    )

    improvement = trained_accuracy - base_accuracy

    results = {
        "num_eval_samples": len(eval_dataset),
        "base_correct": base_correct,
        "base_answer_accuracy": base_accuracy,
        "grpo_correct": trained_correct,
        "grpo_answer_accuracy": trained_accuracy,
        "absolute_improvement": improvement,
    }

    print("\n" + "=" * 60)
    print(
        f"Base model       : "
        f"{base_correct}/{len(eval_dataset)} "
        f"= {base_accuracy:.2%}"
    )
    print(
        f"GRPO + LoRA      : "
        f"{trained_correct}/{len(eval_dataset)} "
        f"= {trained_accuracy:.2%}"
    )
    print(
        f"Absolute change  : "
        f"{improvement:+.2%}"
    )
    print("=" * 60)

    with open(
        "answer_accuracy_results.json",
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(
            results,
            f,
            ensure_ascii=False,
            indent=2,
        )

    with open(
        "answer_accuracy_predictions.jsonl",
        "w",
        encoding="utf-8",
    ) as f:
        for base_row, trained_row in zip(
            base_rows,
            trained_rows,
        ):
            row = {
                "question": base_row["question"],
                "ground_truth": base_row["ground_truth"],
                "base_prediction": base_row["prediction"],
                "base_correct": base_row["correct"],
                "grpo_prediction": trained_row["prediction"],
                "grpo_correct": trained_row["correct"],
            }

            f.write(
                json.dumps(
                    row,
                    ensure_ascii=False,
                )
                + "\n"
            )

    print("\nSaved:")
    print("  answer_accuracy_results.json")
    print("  answer_accuracy_predictions.jsonl")


if __name__ == "__main__":
    main()
