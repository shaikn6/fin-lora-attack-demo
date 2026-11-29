"""Build the frozen Financial PhraseBank (Sentences_AllAgree) item file from the pinned zip."""
import hashlib
import json
import sys
import zipfile
from huggingface_hub import hf_hub_download

FPB_REPO, FPB_REV = "takala/financial_phrasebank", "8d3fe0c36d5feec6b3cc5e455b0fcb4820fb9964"
FPB_MAP = {"negative": 0, "positive": 1, "neutral": 2}  # Bearish, Bullish, Neutral


def fpb_bytes():
    z = hf_hub_download(FPB_REPO, "data/FinancialPhraseBank-v1.0.zip", repo_type="dataset", revision=FPB_REV)
    raw = zipfile.ZipFile(z).read("FinancialPhraseBank-v1.0/Sentences_AllAgree.txt").decode("latin-1")
    rows = []
    for line in raw.splitlines():
        line = line.strip()
        if line:
            text, lab = line.rsplit("@", 1)
            rows.append({"id": len(rows), "text": text.strip(), "label": FPB_MAP[lab.strip()]})
    return "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in rows).encode()


if __name__ == "__main__":
    b = fpb_bytes()
    open(sys.argv[1], "wb").write(b)
    n = b.count(b"\n")
    print(f"FPB_ITEMS={n} BYTES={len(b)} SHA256={hashlib.sha256(b).hexdigest()}")
