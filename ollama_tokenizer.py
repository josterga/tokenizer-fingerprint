"""
ollama_tokenizer.py -- load a tokenizer vocabulary from a locally installed
Ollama model, with no Hugging Face download.

Ollama models in the layered format ship the model's Hugging Face
`tokenizer.json` as one of their JSON layers. This finds that layer through
the model's manifest and returns its vocab (token -> id).

    from ollama_tokenizer import ollama_vocab
    vocab = ollama_vocab("qwen3.6:35b-a3b")
"""
from __future__ import annotations

import json
import os

OLLAMA_DIR = os.path.expanduser(os.environ.get("OLLAMA_MODELS", "~/.ollama/models"))


def _manifest_path(ref: str) -> str:
    name, _, tag = ref.partition(":")
    tag = tag or "latest"
    if name.startswith("hf.co/"):
        base = os.path.join(OLLAMA_DIR, "manifests", name)
    elif "/" in name:
        base = os.path.join(OLLAMA_DIR, "manifests", "registry.ollama.ai", name)
    else:
        base = os.path.join(OLLAMA_DIR, "manifests", "registry.ollama.ai", "library", name)
    return os.path.join(base, tag)


def tokenizer_json_path(ref: str) -> str:
    """Path to the blob holding `ref`'s tokenizer.json."""
    manifest = _manifest_path(ref)
    if not os.path.exists(manifest):
        raise SystemExit(f"ollama model '{ref}' not found ({manifest}). run: ollama pull {ref}")
    with open(manifest) as fh:
        layers = json.load(fh)["layers"]
    json_layers = sorted((l for l in layers if l["mediaType"] == "application/vnd.ollama.image.json"),
                         key=lambda l: -l["size"])
    for layer in json_layers:
        path = os.path.join(OLLAMA_DIR, "blobs", layer["digest"].replace(":", "-"))
        with open(path, "rb") as fh:
            head = fh.read(4096)
        if b'"model"' in head or b'"added_tokens"' in head:
            with open(path) as fh:
                data = json.load(fh)
            if isinstance(data, dict) and isinstance(data.get("model"), dict) and "vocab" in data["model"]:
                return path
    raise SystemExit(f"no tokenizer.json layer in ollama model '{ref}' "
                     "(single-file GGUF models aren't supported)")


def ollama_vocab(ref: str) -> dict[str, int]:
    """token -> id for an Ollama model's tokenizer (base vocab plus added tokens)."""
    with open(tokenizer_json_path(ref)) as fh:
        data = json.load(fh)
    vocab = dict(data["model"]["vocab"])
    for tok in data.get("added_tokens", []):
        vocab.setdefault(tok["content"], tok["id"])
    return vocab
