"""Interactive semantic search CLI powered by VectorForge's C++17 engine."""

from __future__ import annotations

import argparse
import json
import os
import re
import struct
import subprocess
import tempfile
from pathlib import Path

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

RESULT_RE = re.compile(r"^\s*#(\d+)\s+id=(\d+)\s+score=([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)\s*$")
LATENCY_RE = re.compile(r"avg latency:\s*([0-9]+(?:\.[0-9]+)?)\s*us\s*\(([0-9]+(?:\.[0-9]+)?)\s*ms\)")


def load_metadata(meta_path: Path) -> list[dict[str, str]]:
    records: list[dict[str, str]] = []
    with meta_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            records.append({"title": item.get("title", ""), "abstract": item.get("abstract", "")})
    return records


def write_temp_query_bin(vector) -> Path:
    # Writing a 1-row raw binary avoids Windows command-line length limits for 384 floats.
    dim = len(vector)
    fd, raw_name = tempfile.mkstemp(prefix="vf_query_", suffix=".bin")
    path = Path(raw_name)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(struct.pack("<QQ", 1, dim))
            f.write(vector.tobytes())
    except Exception:
        path.unlink(missing_ok=True)
        raise
    return path


def parse_vectorforge_output(stdout: str) -> tuple[list[tuple[int, int, float]], float]:
    results: list[tuple[int, int, float]] = []
    latency_ms = 0.0

    for line in stdout.splitlines():
        m = RESULT_RE.match(line)
        if m:
            rank = int(m.group(1))
            vec_id = int(m.group(2))
            score = float(m.group(3))
            results.append((rank, vec_id, score))
            continue
        lm = LATENCY_RE.search(line)
        if lm:
            latency_ms = float(lm.group(2))

    return results, latency_ms


def run_vectorforge_search(
    exe: Path,
    store: Path,
    algo: str,
    index_path: Path | None,
    query_bin: Path,
    k: int,
    nprobe: int,
    ef_search: int,
) -> tuple[list[tuple[int, int, float]], float]:
    cmd = [
        str(exe),
        "search",
        "--store", str(store),
        "--algo", algo,
        "--metric", "cosine",
        "--k", str(k),
        "--queries", str(query_bin),
    ]
    if algo == "ivf":
        if index_path is None:
            raise ValueError("IVF search requires --ivf-index")
        cmd.extend(["--index", str(index_path), "--nprobe", str(nprobe)])
    elif algo == "hnsw":
        if index_path is None:
            raise ValueError("HNSW search requires --hnsw-index")
        cmd.extend(["--index", str(index_path), "--ef-search", str(ef_search)])

    proc = subprocess.run(cmd, check=True, capture_output=True, text=True)
    return parse_vectorforge_output(proc.stdout)


def format_snippet(text: str, limit: int = 220) -> str:
    clean = " ".join(text.split())
    if len(clean) <= limit:
        return clean
    return clean[: limit - 3].rstrip() + "..."


def print_results(
    results: list[tuple[int, int, float]],
    metadata: list[dict[str, str]],
    algo: str,
    latency_ms: float,
) -> None:
    print(f"\n[{algo.upper()}] latency: {latency_ms:.4f} ms ({len(results)} results)")
    for rank, vec_id, score in results:
        if 0 <= vec_id < len(metadata):
            title = metadata[vec_id]["title"]
            snippet = format_snippet(metadata[vec_id]["abstract"])
        else:
            title = f"<unknown id {vec_id}>"
            snippet = ""
        print(f"  #{rank}  score={score:.4f}  {title}")
        if snippet:
            print(f"      {snippet}")


def run_compare(
    exe: Path,
    store: Path,
    ivf_index: Path,
    hnsw_index: Path,
    query_bin: Path,
    k: int,
    nprobe: int,
    ef_search: int,
    metadata: list[dict[str, str]],
) -> None:
    exact_res, exact_ms = run_vectorforge_search(exe, store, "exact", None, query_bin, k, nprobe, ef_search)
    ivf_res, ivf_ms = run_vectorforge_search(exe, store, "ivf", ivf_index, query_bin, k, nprobe, ef_search)
    hnsw_res, hnsw_ms = run_vectorforge_search(exe, store, "hnsw", hnsw_index, query_bin, k, nprobe, ef_search)

    exact_ids = {vid for _, vid, _ in exact_res}
    denom = max(1, len(exact_ids))
    ivf_recall = len(exact_ids & {vid for _, vid, _ in ivf_res}) / denom
    hnsw_recall = len(exact_ids & {vid for _, vid, _ in hnsw_res}) / denom

    print_results(exact_res, metadata, "exact", exact_ms)
    print("\nSide-by-side summary:")
    print(f"  exact: recall@{k}=1.0000 | latency={exact_ms:.4f} ms")
    print(f"  ivf  : recall@{k}={ivf_recall:.4f} | latency={ivf_ms:.4f} ms (nprobe={nprobe})")
    print(f"  hnsw : recall@{k}={hnsw_recall:.4f} | latency={hnsw_ms:.4f} ms (ef_search={ef_search})")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Semantic search CLI backed by VectorForge.")
    parser.add_argument("--meta", type=Path, default=Path("data/semantic/papers_meta.jsonl"))
    parser.add_argument("--store", type=Path, default=Path("data/semantic/papers.vfvs"))
    parser.add_argument("--ivf-index", type=Path, default=Path("data/semantic/papers.vfif"))
    parser.add_argument("--hnsw-index", type=Path, default=Path("data/semantic/papers.vfhn"))
    parser.add_argument("--exe", type=Path, default=Path("build/vectorforge.exe"))
    parser.add_argument("--algo", choices=("exact", "ivf", "hnsw"), default="hnsw")
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--nprobe", type=int, default=8)
    parser.add_argument("--ef-search", type=int, default=64)
    parser.add_argument("--query", type=str, default=None, help="Run a single query and exit.")
    parser.add_argument("--compare", action="store_true", help="Compare exact, ivf, and hnsw side-by-side.")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if not args.exe.exists():
        raise SystemExit(f"VectorForge binary not found at {args.exe}. Run build.ps1 first.")
    if not args.store.exists():
        raise SystemExit(f"VectorStore file not found at {args.store}. Run build_semantic_index.py first.")
    if not args.meta.exists():
        raise SystemExit(f"Metadata file not found at {args.meta}. Run build_semantic_index.py first.")

    metadata = load_metadata(args.meta)
    print(f"Loaded {len(metadata)} paper records from {args.meta}.")

    import numpy as np
    from sentence_transformers import SentenceTransformer

    print(f"Loading model {MODEL_NAME}...")
    model = SentenceTransformer(MODEL_NAME)

    def handle_query(text: str, compare: bool) -> None:
        vec = model.encode(text, normalize_embeddings=True, convert_to_numpy=True)
        vec = np.ascontiguousarray(vec, dtype=np.float32)
        qbin = write_temp_query_bin(vec)
        try:
            if compare:
                run_compare(
                    args.exe,
                    args.store,
                    args.ivf_index,
                    args.hnsw_index,
                    qbin,
                    args.k,
                    args.nprobe,
                    args.ef_search,
                    metadata,
                )
            else:
                index_path = args.ivf_index if args.algo == "ivf" else args.hnsw_index
                if args.algo == "exact":
                    index_path = None
                results, latency_ms = run_vectorforge_search(
                    args.exe,
                    args.store,
                    args.algo,
                    index_path,
                    qbin,
                    args.k,
                    args.nprobe,
                    args.ef_search,
                )
                print_results(results, metadata, args.algo, latency_ms)
        finally:
            qbin.unlink(missing_ok=True)

    if args.query is not None:
        handle_query(args.query, args.compare)
        return 0

    print("Enter a search query (type ':compare <query>' for exact vs IVF vs HNSW, or 'exit' to quit).")
    while True:
        try:
            raw = input("\nQuery> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not raw:
            continue
        if raw.lower() in {"exit", "quit"}:
            break
        if raw.startswith(":compare"):
            query_text = raw[len(":compare"):].strip()
            if not query_text:
                query_text = input("Compare query> ").strip()
            if query_text:
                handle_query(query_text, compare=True)
        else:
            handle_query(raw, compare=args.compare)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
