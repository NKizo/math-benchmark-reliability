"""Download only public research data into a local cache. No model calls."""

import hashlib
import sys
import zipfile
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
RELEASE = "https://github.com/maoli67660/rlvr-old-answers/releases/download/v1.0/fresh_supplement.zip"
BASE = "https://raw.githubusercontent.com/Kaffaljidhmah2/MATH-Perturb/df4840f680fce405c9449008564574961c7f4df1/math_perturb/math_perturb_"


def prepare(cache):
    cache.mkdir(parents=True, exist_ok=True)

    def verified(name, sha, url=None):
        target = cache / name
        if target.exists():
            payload = target.read_bytes()
        elif url:
            with urlopen(url, timeout=180) as response:
                payload = response.read()
        else:
            with zipfile.ZipFile(cache / "li.zip") as archive:
                payload = archive.read("fresh_supplement/code/data/eval_sets.jsonl")
        if hashlib.sha256(payload).hexdigest() != sha:
            raise ValueError(f"Bad checksum for {name}. Inspect upstream release.")
        if not target.exists():
            target.write_bytes(payload)
        print(name, "OK")

    verified(
        "li.zip",
        "095a4f72657246e0be49bb68b1f3c883e53bd5443f418a4a99207c6c812bb38e",
        RELEASE,
    )
    verified(
        "eval.jsonl", "bb67f5848d0fff6c3943893b785d754969c9b728634a79ab33c3940c7760d028"
    )
    verified(
        "simple.jsonl",
        "2130821d4235dc1f5d962bee7f84a096651bf98fcb17b6dcfd3d0a48875ba5bb",
        BASE + "simple.jsonl",
    )
    verified(
        "hard.jsonl",
        "418ca51e02f3b639a919dda72b5201ce35ac6c6d7d31c3231735beb4ea012dd7",
        BASE + "hard.jsonl",
    )


if __name__ == "__main__":
    prepare(Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "cache")
