"""Encode ML-ArXiv paper abstracts into 384D embeddings and build VectorForge indexes."""

from __future__ import annotations

import argparse
import json
import math
import struct
import subprocess
import time
from pathlib import Path

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
DATASET_NAME = "CShorten/ML-ArXiv-Papers"


def clean_text(value: str | None) -> str:
    if not value:
        return ""
    return " ".join(value.split())


def load_papers(limit: int, local_jsonl: Path | None) -> list[dict[str, str]]:
    papers: list[dict[str, str]] = []

    if local_jsonl is not None:
        with local_jsonl.open("r", encoding="utf-8") as f:
            for line in f:
                if len(papers) >= limit:
                    break
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                title = clean_text(row.get("title", ""))
                abstract = clean_text(row.get("abstract", ""))
                if not title and not abstract:
                    continue
                papers.append({"title": title, "abstract": abstract})
        return papers

    from datasets import load_dataset

    ds = load_dataset(DATASET_NAME, split="train")
    for row in ds:
        if len(papers) >= limit:
            break
        title = clean_text(row.get("title", ""))
        abstract = clean_text(row.get("abstract", ""))
        if not title and not abstract:
            continue
        papers.append({"title": title, "abstract": abstract})
    return papers


def write_raw_bin(path: Path, vectors) -> None:
    count, dim = vectors.shape
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        f.write(struct.pack("<QQ", count, dim))
        f.write(vectors.tobytes())


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build semantic search indexes for ML-ArXiv papers.")
    parser.add_argument("--limit", type=int, default=3000, help="Number of papers to encode (default: 3000).")
    parser.add_argument("--local-jsonl", type=Path, default=None, help="Optional offline JSONL input (title/abstract).")
    parser.add_argument("--out-dir", type=Path, default=Path("data/semantic"), help="Output directory.")
    parser.add_argument("--exe", type=Path, default=Path("build/vectorforge.exe"), help="Path to vectorforge.exe.")
    parser.add_argument("--nlist", type=int, default=0, help="IVF nlist (default: int(sqrt(N))).")
    parser.add_argument("--M", type=int, default=16, help="HNSW M parameter (default: 16).")
    parser.add_argument("--ef-construction", type=int, default=100, help="HNSW ef_construction (default: 100).")
    parser.add_argument("--batch-size", type=int, default=64, help="Embedding batch size (default: 64).")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if args.limit <= 0:
        raise SystemExit("--limit must be positive.")
    if not args.exe.exists():
        raise SystemExit(f"VectorForge binary not found at {args.exe}. Run build.ps1 first.")

    print(f"Loading up to {args.limit} papers...")
    papers = load_papers(args.limit, args.local_jsonl)
    if not papers:
        raise SystemExit("No papers loaded.")

    docs = [f"{p['title']}. {p['abstract']}" if p["abstract"] else p["title"] for p in papers]
    print(
        f"Loaded {len(docs)} papers.\n"
        "NOTE: all-MiniLM-L6-v2 truncates inputs longer than 256 tokens; "
        "tail sentences of very long abstracts are ignored during encoding."
    )

    import numpy as np
    from sentence_transformers import SentenceTransformer

    t_emb_start = time.perf_counter()
    model = SentenceTransformer(MODEL_NAME)
    # normalize_embeddings=True outputs unit-length vectors suited for Cosine similarity.
    embeddings = model.encode(
        docs,
        batch_size=args.batch_size,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=True,
    )
    embeddings = np.ascontiguousarray(embeddings, dtype=np.float32)
    t_emb_end = time.perf_counter()

    if embeddings.ndim != 2 or not np.isfinite(embeddings).all():
        raise RuntimeError(f"Invalid embeddings array: shape={embeddings.shape}")

    n_vecs, dim = embeddings.shape
    args.out_dir.mkdir(parents=True, exist_ok=True)
    meta_path = args.out_dir / "papers_meta.jsonl"
    raw_path = args.out_dir / "papers_raw.bin"
    store_path = args.out_dir / "papers.vfvs"
    ivf_path = args.out_dir / "papers.vfif"
    hnsw_path = args.out_dir / "papers.vfhn"

    with meta_path.open("w", encoding="utf-8") as f:
        for idx, paper in enumerate(papers):
            record = {"id": idx, "title": paper["title"], "abstract": paper["abstract"]}
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    write_raw_bin(raw_path, embeddings)

    nlist = args.nlist if args.nlist > 0 else max(1, min(n_vecs, int(math.sqrt(n_vecs))))

    print(f"\nBuilding VectorForge Cosine indexes (N={n_vecs}, D={dim}, nlist={nlist}, M={args.M})...")
    t_build_start = time.perf_counter()

    subprocess.run(
        [
            str(args.exe),
            "build",
            "--data", str(raw_path),
            "--store", str(store_path),
            "--algo", "ivf",
            "--index", str(ivf_path),
            "--metric", "cosine",
            "--nlist", str(nlist),
        ],
        check=True,
    )

    subprocess.run(
        [
            str(args.exe),
            "build",
            "--data", str(raw_path),
            "--store", str(store_path),
            "--algo", "hnsw",
            "--index", str(hnsw_path),
            "--metric", "cosine",
            "--M", str(args.M),
            "--ef-construction", str(args.ef_construction),
        ],
        check=True,
    )

    t_build_end = time.perf_counter()

    print("\nSummary:")
    print(f"  Embedding time: {t_emb_end - t_emb_start:.2f} s")
    print(f"  C++ build time: {t_build_end - t_build_start:.2f} s")
    for p in (meta_path, raw_path, store_path, ivf_path, hnsw_path):
        mb = p.stat().st_size / (1024 * 1024)
        print(f"  {p} -> {mb:.2f} MB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
