#!/usr/bin/env python3
import json
import random
from pathlib import Path
from transformers import AutoModelForCausalLM, AutoTokenizer

# ---- Seed for reproducibility ----
SEED = 42
random.seed(SEED)

# ---- Base path for all models ----
BASE_PATH = Path("/storage/crtai-fast/crtai5/ttran/khanh/sla_cpt/")

# ---- Fixed entries ----
ENTRIES = [
    # {
    #     "base_model_path": BASE_PATH / "qwen2.5-0.5b_english_wiki/checkpoint-12197",
    #     "target_checkpoints_paths": [
    #         "qwen2.5-0.5b_english_wiki_750M_chinese_wikipedia_corpus_2e_240925",
    #         "qwen2.5-0.5b_english_wiki_150M_en_750M_chinese_wikipedia_corpus_2e_240925",
    #         "qwen2.5-0.5b_english_wiki_1.5B_irish_corpus_240925",
    #         "qwen2.5-0.5b_english_wiki_300M_en_1.5B_irish_corpus_240925",
    #         "qwen2.5-0.5b_english_wiki_1.5Bbasque_corpus_240925",
    #         "qwen2.5-0.5b_english_wiki_300M_en_1.5Bbasque_corpus",
    #     ]
    # },
    {
        "base_model_path": "meta-llama/Llama-2-13b-hf",
        "target_checkpoints_paths": [
            "uccix"
        ]
    },
    {
        "base_model_path": "meta-llama/Llama-2-7b-hf",
        "target_checkpoints_paths": [
            "llama2_7b_full_basque_corpus_grad_clip_1"
        ]
    }
]

# ---- Fixed threshold mapping ----
THRESHOLD_BASE = Path("base_sr_results")

THRESHOLD_JSON_MAP = {
    "qwen2.5-0.5b_english_wiki_750M_chinese_wikipedia_corpus_2e_240925": "threshold_selection_q2.5-zh.json",
    "qwen2.5-0.5b_english_wiki_150M_en_750M_chinese_wikipedia_corpus_2e_240925": "threshold_selection_q2.5-en+zh.json",
    "qwen2.5-0.5b_english_wiki_1.5B_irish_corpus_240925": "threshold_selection_q2.5-ga.json",
    "qwen2.5-0.5b_english_wiki_300M_en_1.5B_irish_corpus_240925": "threshold_selection_q2.5-en+ga.json",
    "qwen2.5-0.5b_english_wiki_1.5Bbasque_corpus_240925": "threshold_selection_q2.5-eu.json",
    "qwen2.5-0.5b_english_wiki_300M_en_1.5Bbasque_corpus": "threshold_selection_q2.5-en+eu.json",
    "llama2_7b_full_basque_corpus_grad_clip_1": "threshold_selection_l2-7b-eu.json",
    "uccix": "threshold_selection_l2-13b-ga.json",
}

# ---- Output path ----
OUTPUT_PATH = Path("swapped_models")
OUTPUT_PATH.mkdir(parents=True, exist_ok=True)

# ---- Load model ----
def load_model(model_path: Path):
    return AutoModelForCausalLM.from_pretrained(str(model_path))

# ---- Layer swapping ----
def swap_layers(base_model, cpt_model, layer_indices):
    """Swap selected layers from base_model (semantic hub) into CPT model."""
    base_layers = base_model.model.layers
    cpt_layers = cpt_model.model.layers

    for idx in layer_indices:
        cpt_layers[idx].load_state_dict(base_layers[idx].state_dict())
        print(f"  Swapped layer {idx}")

    return cpt_model

# ---- Random layer selection ----
def select_random_layers(num_layers, n):
    return random.sample(list(range(num_layers)), n)

# ---- Main run function ----
def run():
    swap_methods = [
        "semantic_hub_swap",  # total_layers - interface_layers
        "random_swap"         # same number of layers randomly
    ]

    for entry in ENTRIES:
        base_model_path = entry["base_model_path"]
        tokenizer = AutoTokenizer.from_pretrained(str(base_model_path))

        for ckpt_name in entry["target_checkpoints_paths"]:
            print(ckpt_name)
            checkpoint_base_path = BASE_PATH / ckpt_name
            if not checkpoint_base_path.exists():
                print(f"Checkpoint base path does not exist: {checkpoint_base_path}, skipping.")
                continue

            checkpoint_dirs = sorted(checkpoint_base_path.glob("checkpoint-*"))
            if not checkpoint_dirs:
                print(f"No checkpoint-* folders found in {checkpoint_base_path}, skipping.")
                continue

            # Load interface layers from threshold file
            threshold_file = THRESHOLD_BASE / THRESHOLD_JSON_MAP[ckpt_name]
            if not threshold_file.exists():
                print(f"Missing threshold file: {threshold_file}, skipping.")
                continue

            with open(threshold_file, "r") as f:
                threshold_data = json.load(f)
            interface_layers = threshold_data.get("selected_layers", [])
            print(f"{ckpt_name} interface layers: {interface_layers}")

            # Prepare metadata (random layers are also stored)
            base_model_sample = load_model(checkpoint_dirs[0])
            num_layers = len(base_model_sample.model.layers)
            print(num_layers)
            semantic_hub_layers = [l for l in range(num_layers) if l not in interface_layers]
            random_layers = select_random_layers(num_layers, len(semantic_hub_layers))

            metadata = {
                "interface_layers": interface_layers,
                "semantic_hub_layers": semantic_hub_layers,
                "random_layers": random_layers
            }

            # Save metadata JSON per target checkpoint
            meta_file = OUTPUT_PATH / ckpt_name / "metadata.json"
            meta_file.parent.mkdir(parents=True, exist_ok=True)
            with open(meta_file, "w") as f:
                json.dump(metadata, f, indent=2)
            print(f"Saved metadata to {meta_file}")

            # ---- Swap and save models per checkpoint folder ----

            for ckpt_dir in checkpoint_dirs:
                print(f"Processing checkpoint folder: {ckpt_dir}")
                base_model = load_model(base_model_path)   # semantic hub
                cpt_model = load_model(ckpt_dir)           # target CPT

                for swap_method in swap_methods:
                    if swap_method == "semantic_hub_swap":
                        layer_indices = semantic_hub_layers
                    elif swap_method == "random_swap":
                        layer_indices = random_layers
                    else:
                        raise ValueError(f"Unknown swap_method: {swap_method}")

                    new_model = swap_layers(base_model, cpt_model, layer_indices)

                    # Save swapped model
                    save_dir = OUTPUT_PATH / ckpt_name / swap_method / ckpt_dir.name
                    save_dir.mkdir(parents=True, exist_ok=True)
                    new_model.save_pretrained(str(save_dir))
                    tokenizer.save_pretrained(str(save_dir))
                    print(f"Saved new model to {save_dir}")

if __name__ == "__main__":
    run()
