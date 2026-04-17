"""
FineWeb-Edu dataset (for srs pretraining)
https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu
Downloads and tokenizes the data and saves data shards to disk.
Run simply as:
$ python fineweb.py
Will save shards to the local directory "edu_fineweb10B".
"""

import os
from itertools import islice
import numpy as np
import tiktoken
from datasets import load_dataset # pip install datasets
from tqdm import tqdm # pip install tqdm

# ------------------------------------------
local_dir = "edu_fineweb10B"
remote_name = "sample-10BT"
shard_size = int(os.environ.get("FW_SHARD_SIZE", 2_000_000))
max_docs = int(os.environ.get("FW_MAX_DOCS", 20_000))
streaming = os.environ.get("FW_STREAMING", "1") == "1"
force_local = os.environ.get("FW_FORCE_LOCAL", "0") == "1"

# create the cache the local directory if it doesn't exist yet
DATA_CACHE_DIR = os.path.join(os.path.dirname(__file__), local_dir)
os.makedirs(DATA_CACHE_DIR, exist_ok=True)

# init the tokenizer
enc = tiktoken.get_encoding("gpt2")
eot = enc._special_tokens['<|endoftext|>'] # end of text token
def tokenize(doc):
    # tokenizes a single document and returns a numpy array of uint16 tokens
    tokens = [eot] # the special <|endoftext|> token delimits all documents
    tokens.extend(enc.encode_ordinary(doc["text"]))
    tokens_np = np.array(tokens)
    assert (0 <= tokens_np).all() and (tokens_np < 2**16).all(), "token dictionary too large for uint16"
    tokens_np_uint16 = tokens_np.astype(np.uint16)
    return tokens_np_uint16

def write_datafile(filename, tokens_np):
    np.save(filename, tokens_np)

def iter_local_docs(limit):
    input_path = os.path.join(os.path.dirname(__file__), "input.txt")
    with open(input_path, "r", encoding="utf-8") as f:
        text = f.read()
    chunks = [c.strip() for c in text.split("\n\n") if c.strip()]
    if not chunks:
        chunks = [text]
    if limit <= 0:
        limit = len(chunks)
    for i in range(limit):
        yield {"text": chunks[i % len(chunks)]}

def main():
    print(f"fineweb config: remote={remote_name} shard_size={shard_size} max_docs={max_docs} streaming={streaming} force_local={force_local}")

    docs = None
    if not force_local:
        try:
            docs = load_dataset("HuggingFaceFW/fineweb-edu", name=remote_name, split="train", streaming=streaming)
            if max_docs > 0:
                docs = islice(docs, max_docs)
        except Exception as e:
            print(f"warning: failed to load FineWeb from HuggingFace ({type(e).__name__}: {e})")
            print("warning: falling back to local input.txt to generate tiny shards")

    if docs is None:
        docs = iter_local_docs(max_docs if max_docs > 0 else 20000)

    # tokenize all documents and write output shards, each of shard_size tokens (last shard has remainder)
    shard_index = 0
    all_tokens_np = np.empty((shard_size,), dtype=np.uint16)
    token_count = 0
    progress_bar = None

    for doc in docs:
        tokens = tokenize(doc)

        if token_count + len(tokens) < shard_size:
            all_tokens_np[token_count:token_count+len(tokens)] = tokens
            token_count += len(tokens)
            if progress_bar is None:
                progress_bar = tqdm(total=shard_size, unit="tokens", desc=f"Shard {shard_index}")
            progress_bar.update(len(tokens))
        else:
            split = "val" if shard_index == 0 else "train"
            filename = os.path.join(DATA_CACHE_DIR, f"edufineweb_{split}_{shard_index:06d}")
            remainder = shard_size - token_count
            if progress_bar is not None:
                progress_bar.update(remainder)
                progress_bar.close()
            all_tokens_np[token_count:token_count+remainder] = tokens[:remainder]
            write_datafile(filename, all_tokens_np)
            shard_index += 1
            progress_bar = None
            all_tokens_np[0:len(tokens)-remainder] = tokens[remainder:]
            token_count = len(tokens)-remainder

    if token_count != 0:
        split = "val" if shard_index == 0 else "train"
        filename = os.path.join(DATA_CACHE_DIR, f"edufineweb_{split}_{shard_index:06d}")
        write_datafile(filename, all_tokens_np[:token_count])
        if progress_bar is not None:
            progress_bar.close()

    # Ensure both splits exist for train_gpt2.py even on tiny runs.
    existing = os.listdir(DATA_CACHE_DIR)
    has_train = any("train" in f and f.endswith(".npy") for f in existing)
    val_files = [f for f in existing if "val" in f and f.endswith(".npy")]
    if (not has_train) and val_files:
        val_path = os.path.join(DATA_CACHE_DIR, val_files[0])
        val_tokens = np.load(val_path)
        cut = max(1, len(val_tokens) // 2)
        np.save(val_path, val_tokens[:cut])
        train_path = os.path.join(DATA_CACHE_DIR, "edufineweb_train_000001.npy")
        np.save(train_path, val_tokens[cut:])
        print("created tiny fallback train shard from val shard")

if __name__ == "__main__":
    main()
