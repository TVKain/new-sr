#!/usr/bin/env python3
import json
from pathlib import Path
from typing import List
import numpy as np
from sklearn.cluster import KMeans

def select_threshold_by_kmeans(json_path: str, k: int = 2) -> float:
    """
    Select threshold using K-means clustering: cluster layer accuracies into k groups and take
    the max of the smaller cluster as the threshold.
    """
    data = json.loads(Path(json_path).read_text())
    layer_acc = np.array([acc for idx, acc in data["layer_accuracy"] if idx > 0]).reshape(-1, 1)

    kmeans = KMeans(n_clusters=k, random_state=0, n_init=10)
    kmeans.fit(layer_acc)
    labels = kmeans.labels_
    cluster_centers = kmeans.cluster_centers_.flatten()

    # Select the cluster with smaller center as the "low accuracy cluster"
    low_cluster = np.argmin(cluster_centers)
    threshold = layer_acc[labels == low_cluster].max()

    return threshold, labels

def select_interface_layers(json_path: str, threshold: float) -> List[int]:
    """
    Select interface layers based on threshold.
    """
    data = json.loads(Path(json_path).read_text())
    selected_layers = []
    for layer_idx, acc in data["layer_accuracy"]:
        if layer_idx == 0:
            continue  # skip embedding
        if acc <= threshold:
            selected_layers.append(layer_idx - 1)  # adjust index
    return selected_layers

def main():
    base_path = Path("/storage/crtai-fast/crtai5/ttran/khanh/sentence_retrieval/base_sr_results")

    # Map model names to their JSON paths
    json_path_map = {
        "q2.5-zh": "qwen2.5-0.5b_english_wiki_750M_chinese_wikipedia_corpus_2e_240925/20250926_220905_checkpoint-2944.json",
        "q2.5-en+zh": "qwen2.5-0.5b_english_wiki_150M_en_750M_chinese_wikipedia_corpus_2e_240925/20250926_222834_checkpoint-3494.json",
        "q2.5-ga": "qwen2.5-0.5b_english_wiki_1.5B_irish_corpus_240925/20250926_205659_checkpoint-2854.json",
        "q2.5-en+ga": "qwen2.5-0.5b_english_wiki_300M_en_1.5B_irish_corpus_240925/20250926_205825_checkpoint-3130.json",
        "q2.5-eu": "qwen2.5-0.5b_english_wiki_1.5Bbasque_corpus_240925/20250926_220755_checkpoint-2424",
        "q2.5-en+eu": "qwen2.5-0.5b_english_wiki_300M_en_1.5Bbasque_corpus/20250926_205541_checkpoint-2972.json",
        "l2-7b-eu": "llama2_7b_full_basque_corpus_grad_clip_1/20250926_205426_checkpoint-10200.json",
        "l2-13b-ga": "uccix/20250926_220643_checkpoint-4280.json",
    }

    output_json_map = {k: f"threshold_selection_{k}.json" for k in json_path_map.keys()}

    for model_name, rel_path in json_path_map.items():
        path = base_path / rel_path
        if not path.exists():
            print(f"[WARN] File {path} not found, skipping.")
            continue

        print(f"Processing {path} ...")
        threshold, labels = select_threshold_by_kmeans(path)
        layers = select_interface_layers(path, threshold)

        output_data = {
            "threshold": round(float(threshold), 4),
            "selected_layers": layers,
            "cluster_labels": labels.tolist()
        }

        out_file = base_path / output_json_map[model_name]
        with out_file.open("w") as f:
            json.dump(output_data, f, indent=4)
        print(f"[INFO] Saved results to {out_file}")

if __name__ == "__main__":
    main()
