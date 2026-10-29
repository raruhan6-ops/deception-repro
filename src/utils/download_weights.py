"""Download the model weights the pipeline needs (OpenFace 3.0 + Qwen2.5 LLMs).

OpenFace weights come from huggingface.co/nutPace/openface_weights, the repo linked by the
official OpenFace-3.0 README (github.com/CMU-MultiComp-Lab/OpenFace-3.0). Only the three
files we use are fetched. RetinaFace loads weights/mobilenetV1X0.25_pretrain.tar from a
hard-coded relative path, so scripts must run from the repo root.

Usage: python -m src.utils.download_weights [--llms qwen1.5b qwen3b]
"""
import argparse

from huggingface_hub import hf_hub_download, snapshot_download

from src.utils.io import ROOT, load_config

OPENFACE = [("Alignment_RetinaFace.pth", "weights/openface"), ("MTL_backbone.pth", "weights/openface"),
            ("mobilenetV1X0.25_pretrain.tar", "weights")]

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--llms", nargs="*", default=["qwen1.5b", "qwen3b"], help="keys from configs/llm.yaml")
    a = ap.parse_args()
    for fname, sub in OPENFACE:
        print(hf_hub_download("nutPace/openface_weights", fname, local_dir=str(ROOT / sub)))
    models = load_config("llm")["models"]
    for key in a.llms:
        print(snapshot_download(models[key]["id"], allow_patterns=["*.json", "*.safetensors", "*.txt"]))
