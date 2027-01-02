"""Convert SIFT-128 (.fvecs or HDF5) into VectorForge's raw binary format.

VectorForge raw format (little-endian):
    [uint64 count][uint64 dim][count * dim float32]
"""

from __future__ import annotations

import argparse
import struct
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np

EXPECTED_DIM = 128


def print_download_help() -> None:
    print(
        "How to obtain SIFT-128 data:\n\n"
        "Option 1 - Texmex .fvecs archive (no h5py needed):\n"
        "  Download: ftp://ftp.irisa.fr/local/texmex/corpus/sift.tar.gz\n"
        "  Extract sift_base.fvecs and sift_query.fvecs, then run:\n"
        "    python scripts/prepare_sift.py \\\n"
        "      --fvecs-base path/to/sift_base.fvecs \\\n"
        "      --fvecs-query path/to/sift_query.fvecs\n\n"
        "Option 2 - ann-benchmarks HDF5 file (requires h5py):\n"
        "  Download: sift-128-euclidean.hdf5 from ann-benchmarks.com\n"
        "  Then run:\n"
        "    python scripts/prepare_sift.py --hdf5 path/to/sift-128-euclidean.hdf5\n"
    )


def parse_sizes(raw: str) -> list[int]:
    sizes: list[int] = []
    for part in raw.split(","):
        part = part.strip()
        if not part:
            continue
        value = int(part)
        if value <= 0:
            raise ValueError(f"Subset size must be positive, got {value}")
        sizes.append(value)
    if not sizes:
        raise ValueError("Provide at least one subset size in --sizes")
    return sizes


def size_label(n: int) -> str:
    if n % 1000 == 0:
        return f"sift_{n // 1000}k.bin"
    return f"sift_{n}.bin"


def read_fvecs(path: Path) -> "np.ndarray":
    import numpy as np

    # Each .fvecs vector starts with a 4-byte int32 dimension prefix before its float32 values.
    raw = np.fromfile(path, dtype=np.int32)
    if raw.size == 0:
        raise ValueError(f"Empty .fvecs file: {path}")

    dim = int(raw[0])
    if dim <= 0:
        raise ValueError(f"Invalid vector dimension {dim} in {path}")

    stride = dim + 1
    if raw.size % stride != 0:
        raise ValueError(f"File length is not a multiple of (dim + 1) * 4 in {path}")

    rows = raw.reshape(-1, stride)
    if not np.all(rows[:, 0] == dim):
        raise ValueError(f"Inconsistent dimension prefixes found in {path}")

    # Reinterpret the float32 payload bits without copying until ensuring C-contiguity.
    return np.ascontiguousarray(rows[:, 1:].view(np.float32))


def read_hdf5(path: Path) -> tuple["np.ndarray", "np.ndarray"]:
    import numpy as np

    # Lazy import so users converting .fvecs files do not need h5py installed.
    import h5py

    with h5py.File(path, "r") as f:
        if "train" not in f or "test" not in f:
            raise ValueError(f"HDF5 file {path} must contain 'train' and 'test' datasets")
        base = np.ascontiguousarray(f["train"][:], dtype=np.float32)
        queries = np.ascontiguousarray(f["test"][:], dtype=np.float32)
    return base, queries


def validate_vectors(name: str, vectors: "np.ndarray", expected_dim: int) -> None:
    import numpy as np

    if vectors.ndim != 2:
        raise ValueError(f"{name} must be 2D, got shape {vectors.shape}")
    if vectors.dtype != np.float32:
        raise ValueError(f"{name} must be float32, got {vectors.dtype}")
    if vectors.shape[1] != expected_dim:
        raise ValueError(f"{name} has dim {vectors.shape[1]}, expected {expected_dim}")
    if not np.isfinite(vectors).all():
        raise ValueError(f"{name} contains NaN or Inf values")


def write_raw_bin(path: Path, vectors: "np.ndarray") -> None:
    import numpy as np

    arr = np.ascontiguousarray(vectors, dtype=np.float32)
    count, dim = arr.shape
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        # Matches VectorStore::load_raw_dataset: little-endian [uint64 count][uint64 dim].
        f.write(struct.pack("<QQ", count, dim))
        f.write(arr.tobytes())


def verify_raw_bin(path: Path, expected_count: int, expected_dim: int) -> None:
    with path.open("rb") as f:
        header = f.read(16)
    if len(header) != 16:
        raise RuntimeError(f"Truncated header in {path}")
    count, dim = struct.unpack("<QQ", header)
    expected_bytes = 16 + count * dim * 4
    actual_bytes = path.stat().st_size
    if count != expected_count or dim != expected_dim or actual_bytes != expected_bytes:
        raise RuntimeError(
            f"Header/size mismatch in {path}: header=({count}, {dim}), "
            f"actual={actual_bytes} bytes, expected={expected_bytes} bytes"
        )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Convert SIFT-128 into VectorForge raw binary format.")
    parser.add_argument("--print-download-help", action="store_true", help="Print dataset download instructions and exit.")
    parser.add_argument("--fvecs-base", type=Path, help="Path to sift_base.fvecs.")
    parser.add_argument("--fvecs-query", type=Path, help="Path to sift_query.fvecs.")
    parser.add_argument("--hdf5", type=Path, help="Path to sift-128-euclidean.hdf5.")
    parser.add_argument("--sizes", type=str, default="1000,10000,100000", help="Comma-separated base subset sizes.")
    parser.add_argument("--num-queries", type=int, default=200, help="Number of query vectors to write (default: 200).")
    parser.add_argument("--out-dir", type=Path, default=Path("data/sift"), help="Output directory (default: data/sift).")
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    if args.print_download_help:
        print_download_help()
        return 0

    using_fvecs = args.fvecs_base is not None or args.fvecs_query is not None
    using_hdf5 = args.hdf5 is not None
    if using_fvecs == using_hdf5:
        parser.error("Specify either (--fvecs-base and --fvecs-query) or --hdf5.")
    if using_fvecs and (args.fvecs_base is None or args.fvecs_query is None):
        parser.error("Both --fvecs-base and --fvecs-query are required in .fvecs mode.")
    if args.num_queries <= 0:
        parser.error("--num-queries must be positive.")

    sizes = parse_sizes(args.sizes)

    if using_fvecs:
        base = read_fvecs(args.fvecs_base)
        queries = read_fvecs(args.fvecs_query)
    else:
        base, queries = read_hdf5(args.hdf5)

    validate_vectors("base", base, EXPECTED_DIM)
    validate_vectors("queries", queries, EXPECTED_DIM)

    print(f"Loaded base={base.shape} ({base.dtype}), queries={queries.shape} ({queries.dtype})")

    wrote_any = False
    for size in sizes:
        if size > base.shape[0]:
            print(f"WARNING: skipping size {size} (exceeds available {base.shape[0]} base vectors)")
            continue
        out_path = args.out_dir / size_label(size)
        subset = base[:size]
        write_raw_bin(out_path, subset)
        verify_raw_bin(out_path, size, EXPECTED_DIM)
        size_mb = out_path.stat().st_size / (1024 * 1024)
        print(f"Wrote {out_path} ({size} x {EXPECTED_DIM}, {size_mb:.2f} MB)")
        wrote_any = True

    if not wrote_any:
        print("WARNING: no base subset files were written.")

    num_q = min(args.num_queries, queries.shape[0])
    if args.num_queries > queries.shape[0]:
        print(f"WARNING: capping --num-queries from {args.num_queries} to {queries.shape[0]}")

    query_out = args.out_dir / "sift_queries.bin"
    write_raw_bin(query_out, queries[:num_q])
    verify_raw_bin(query_out, num_q, EXPECTED_DIM)
    q_mb = query_out.stat().st_size / (1024 * 1024)
    print(f"Wrote {query_out} ({num_q} x {EXPECTED_DIM}, {q_mb:.2f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
