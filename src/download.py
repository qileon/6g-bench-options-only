"""Download the public 6G-Bench files from the authors' repository.

The files are pinned to one commit and checked with SHA-256, so the numbers in
this repository can always be reproduced from the same data.
"""
import hashlib
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

COMMIT = "2e2d5a7332fc6c38280928571d3f0311d81128b9"
BASE = f"https://raw.githubusercontent.com/maferrag/6G-Bench/{COMMIT}/"
DATA = Path(__file__).resolve().parent.parent / "data"
RUNS = "Small & Tiny LLM Evaluation/6gbench_mcq_eval_results_"

FILES = {
    "eval.zip": ("Data/6GBench_3k_Validated.zip",
                 "c869f43d5c9596b3bff38fd4f3e2d757360e8d271bb90255f995c733bbcfeb8b"),
    "pool.zip": ("Data/6GBench_10k.zip",
                 "47c0a078b7f546359274e61a06d9d27c10a2b52570e010cb5deddc59e3655c52"),
    "SmolLM2-135M.json": (RUNS + "HuggingFaceTB_SmolLM2-135M-Instruct_debug.json",
                          "1b7ae85df6d0f7f3c93ebd19b6687ad26ebe3cabefa605cf0efad28bda38c3a9"),
    "Llama-3.2-1B.json": (RUNS + "meta-llama_Llama-3.2-1B-Instruct_debug.json",
                          "7ab054c77ab6f353780f83ffb72e68f1f10a6ccf102830ad5fcedca4b996debd"),
    "Qwen2.5-1.5B.json": (RUNS + "Qwen_Qwen2.5-1.5B-Instruct_debug.json",
                          "9bc4c7d341cf1a61ff61f6a504260d7f8137fd1f5f066a480330426769909877"),
    "Qwen2.5-7B.json": (RUNS + "Qwen_Qwen2.5-7B-Instruct_debug.json",
                        "32ff38434a30290bfec9a256989ba6ae0f9b46cdc038698502228950a747bb7b"),
}


def fetch(name):
    path, expected = FILES[name]
    target = DATA / name
    if target.exists() and hashlib.sha256(target.read_bytes()).hexdigest() == expected:
        return f"{name}: already here"
    with urllib.request.urlopen(BASE + urllib.parse.quote(path), timeout=120) as response:
        content = response.read()
    if hashlib.sha256(content).hexdigest() != expected:
        raise ValueError(f"{name}: the checksum does not match")
    target.write_bytes(content)
    return f"{name}: downloaded ({len(content) / 1e6:.1f} MB)"


if __name__ == "__main__":
    DATA.mkdir(exist_ok=True)
    with ThreadPoolExecutor(3) as pool:
        for line in pool.map(fetch, FILES):
            print(line)
