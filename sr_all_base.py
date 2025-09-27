#!/usr/bin/env python3
import json
from pathlib import Path
import gc
from datetime import datetime

import torch
from torch import Tensor
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
import matplotlib.pyplot as plt

# -------------------------- Settings --------------------------
TOP_FOLDER = Path("/storage/crtai-fast/crtai5/ttran/khanh/sla_cpt")  # top-level folder containing multiple models
BASE_LANG = "eng_Latn"

# Map folder name → target language
FOLDER_LANG_MAP = {
#    "qwen2.5-0.5b_english_wiki_750M_chinese_wikipedia_corpus_2e_240925": "cmn_Hans",
    "qwen2.5-0.5b_english_wiki_150M_en_750M_chinese_wikipedia_corpus_2e_240925": "cmn_Hans",
    # "qwen2.5-0.5b_english_wiki_1.5B_irish_corpus_240925": "gle_Latn",
    # "qwen2.5-0.5b_english_wiki_300M_en_1.5B_irish_corpus_240925": "gle_Latn",
    # "qwen2.5-0.5b_english_wiki_1.5Bbasque_corpus_240925": "eus_Latn",
    # "qwen2.5-0.5b_english_wiki_300M_en_1.5Bbasque_corpus": "eus_Latn",
    # "uccix": "gle_Latn",
    # "llama2_7b_full_basque_corpus_grad_clip_1": "eus_Latn",
}

ARTIFACT_OUT = Path("base_sr_results")
ARTIFACT_OUT.mkdir(parents=True, exist_ok=True)

# -------------------------- Utilities --------------------------
def load_model(model_path: str, device_map="auto") -> AutoModelForCausalLM:
    print(f"Loading model from {model_path}")
    return AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        device_map=device_map,
    )


def cosine_similarity(first: Tensor, second: Tensor) -> Tensor:
    first_norm = first / torch.linalg.norm(first, dim=1, keepdim=True)
    second_norm = second / torch.linalg.norm(second, dim=1, keepdim=True)
    return first_norm @ second_norm.T


def margin_based_scoring(first: Tensor, second: Tensor, k=4, variant="ratio", eps=1e-6) -> Tensor:
    a = cosine_similarity(first, second)
    if variant == "absolute":
        return a
    nn_k_row = torch.topk(a, k=min(k, a.size(1)), dim=1).values
    nn_k_col = torch.topk(a, k=min(k, a.size(0)), dim=0).values
    row_mean = nn_k_row.mean(dim=1, keepdim=True)
    col_mean = nn_k_col.mean(dim=0, keepdim=True)
    b = (row_mean + col_mean) * 0.5 + eps
    return a - b if variant == "distance" else a / b


def layer_accuracy(score: Tensor) -> float:
    device = score.device
    preds = score.argmax(dim=1)
    return (preds == torch.arange(score.size(0), device=device)).float().mean().item()


@torch.no_grad()
def layer_sentence_representation(model, tokenizer, sentences: list[str], batch_size=16, device=None) -> dict[int, Tensor]:
    temp: dict[int, list[Tensor]] = {}
    for start in range(0, len(sentences), batch_size):
        batch = sentences[start:start + batch_size]
        tokens = tokenizer(batch, return_tensors="pt", padding=True)
        tokens = {k: v.to(device) for k, v in tokens.items()}
        hidden_states = model(**tokens, output_hidden_states=True, use_cache=False).hidden_states
        for i, hs in enumerate(hidden_states):
            mean_hs = mean_hidden_state(hs, tokens["attention_mask"]).cpu()
            temp.setdefault(i, []).append(mean_hs)
        del hidden_states, tokens
        torch.cuda.empty_cache()
    return {i: torch.cat(temp[i], dim=0) for i in temp}


def mean_hidden_state(hidden_states: Tensor, attention_mask: Tensor) -> Tensor:
    mask = attention_mask.unsqueeze(-1).to(hidden_states.dtype)
    summed = (hidden_states * mask).sum(dim=1)
    count = mask.sum(dim=1)
    return summed / count


def generate_json_artifact(model_path: str, layer_acc: dict[int, float], base_lang: str, target_lang: str, folder_out: Path, avg_acc: float):
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    artifact = {
        "model_path": model_path,
        "base_lang": base_lang,
        "target_lang": target_lang,
        "timestamp": datetime.now().isoformat(),
        "layer_accuracy": sorted(layer_acc.items()),
        "avg_accuracy": avg_acc
    }
    folder_out.mkdir(parents=True, exist_ok=True)
    json_path = folder_out / f"{timestamp}_{Path(model_path).name}.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(artifact, f, indent=4, ensure_ascii=False)
    return json_path


def plot_layer_accuracy(json_files: list[Path], save_path: Path):
    plt.figure(figsize=(10, 5))
    for jf in json_files:
        data = json.load(open(jf, "r", encoding="utf-8"))
        layer_acc_pairs = data.get("layer_accuracy", [])
        layer_acc_pairs.sort(key=lambda x: x[0])
        layers = [p[0] for p in layer_acc_pairs]
        acc = [p[1] for p in layer_acc_pairs]
        label = f"{Path(data['model_path']).name} | avg={data.get('avg_accuracy', 0):.3f}"
        plt.plot(layers, acc, marker="o", label=label)

    plt.xlabel("Layer")
    plt.ylabel("Accuracy")
    plt.title("Sentence Retrieval Accuracy per Layer")
    plt.grid(True)
    plt.legend(loc="center left", bbox_to_anchor=(1, 0.5))
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
    print(f"Plot saved to {save_path}")


def generate_summary_json(summary: dict, out_path: Path):
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=4, ensure_ascii=False)
    print(f"Summary JSON saved to {out_path}")


# -------------------------- Main --------------------------
def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_folders = [f for f in TOP_FOLDER.iterdir() if f.is_dir()]

    for model_folder in model_folders:
        model_name = model_folder.name
        target_lang = FOLDER_LANG_MAP.get(model_name, "unknown")

        if target_lang == "unknown":
            print(f"Skip {model_name}")
            continue

        print(f"\n=== Processing model: {model_name} | target_lang: {target_lang} ===")

        checkpoint_dirs = sorted(model_folder.glob("checkpoint-*"),
                                 key=lambda x: int(x.name.split("-")[-1]) if "-" in x.name else 0)

        print(checkpoint_dirs)
        if not checkpoint_dirs:
            print(f"  No checkpoint-* folders in {model_folder}, skipping.")
            continue

        folder_out = ARTIFACT_OUT / model_name
        folder_out.mkdir(parents=True, exist_ok=True)

        base_data = load_dataset("openlanguagedata/flores_plus", BASE_LANG)["dev"]["text"]
        target_data = load_dataset("openlanguagedata/flores_plus", target_lang)["dev"]["text"]

        json_files = []
        layer_acc_sum = None
        num_checkpoints = 0
        summary_acc = {}  # <-- for final per-model summary

        for ckpt in checkpoint_dirs:
            step = ckpt.name.split("-")[-1]
            print(f"  Processing checkpoint: {ckpt}")
            model = load_model(str(ckpt), device_map=device)
            model.eval()
            tokenizer = AutoTokenizer.from_pretrained(str(ckpt))
            if tokenizer.pad_token is None:
                tokenizer.pad_token = tokenizer.eos_token or tokenizer.unk_token

            base_ret = layer_sentence_representation(model, tokenizer, base_data, batch_size=32, device=device)
            target_ret = layer_sentence_representation(model, tokenizer, target_data, batch_size=32, device=device)

            layer_acc = {i: layer_accuracy(margin_based_scoring(base_ret[i], target_ret[i])) for i in base_ret.keys()}
            avg_acc = float(sum(layer_acc.values()) / len(layer_acc))

            # Save per-checkpoint JSON
            json_file = generate_json_artifact(str(ckpt), layer_acc, BASE_LANG, target_lang, folder_out, avg_acc)
            json_files.append(json_file)

            # Save to summary dict
            summary_acc[step] = avg_acc

            if layer_acc_sum is None:
                layer_acc_sum = layer_acc.copy()
            else:
                for k in layer_acc.keys():
                    layer_acc_sum[k] += layer_acc[k]
            num_checkpoints += 1

            del model
            del tokenizer
            torch.cuda.empty_cache()
            gc.collect()

        # Average accuracy across checkpoints
        avg_layer_acc = {k: v / num_checkpoints for k, v in layer_acc_sum.items()}
        folder_avg_acc = float(sum(avg_layer_acc.values()) / len(avg_layer_acc))
        print(f"  Average accuracy for {model_name}: {folder_avg_acc:.4f}")

        # Plot all checkpoints for this model
        plot_path = folder_out / f"{model_name}_layer_accuracy_plot.png"
        plot_layer_accuracy(json_files, plot_path)

        # Save summary JSON {step: avg_acc}
        summary_path = folder_out / f"{model_name}_summary.json"
        generate_summary_json(summary_acc, summary_path)


if __name__ == "__main__":
    main()
