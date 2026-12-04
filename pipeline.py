"""Start the Finance RAG system using already-processed data.

By default this script:
1. Checks that Qdrant is running and already contains the indexed chunks
   (re-indexes from data/embeddings only if the collection is empty or missing).
2. Starts the FastAPI server (retrieval + generation + Langfuse tracing).
3. Sends a sample question through the API.

Usage:
    python pipeline.py              # normal run, uses existing index
    python pipeline.py --reindex    # rebuild Qdrant from the saved embeddings
    python pipeline.py --full       # rerun ingest, chunking, embed, then index
    python pipeline.py --no-sample  # skip the sample question
    python pipeline.py --index-only # make sure Qdrant is indexed, then exit (used by Docker)

The script expects Qdrant to already be running on localhost:6333
(override with the QDRANT_HOST / QDRANT_PORT environment variables).
"""

from pathlib import Path
import argparse
import json
import os
import subprocess
import sys
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
EMBEDDINGS_PATH = ROOT / "data" / "embeddings" / "chunks_with_embeddings.jsonl"

HOST = "127.0.0.1"
PORT = 8000
API_URL = f"http://{HOST}:{PORT}"

QDRANT_URL = f"http://{os.getenv('QDRANT_HOST', 'localhost')}:{os.getenv('QDRANT_PORT', '6333')}"
COLLECTION_NAME = "finance_chunks"

SAMPLE_QUESTION = "Which product category had the largest revenue?"


def environment() -> dict[str, str]:
    env = os.environ.copy()
    current = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = str(SRC) + (os.pathsep + current if current else "")
    return env


def run_module(module: str) -> None:
    print(f"\n>>> Running {module}")
    subprocess.run(
        [sys.executable, "-m", module],
        cwd=ROOT,
        env=environment(),
        check=True,
    )


def qdrant_point_count() -> int:
    """Return the number of points in the collection (0 if it does not exist)."""
    try:
        with urlopen(f"{QDRANT_URL}/collections/{COLLECTION_NAME}", timeout=5) as response:
            data = json.loads(response.read().decode("utf-8"))
        return int(data["result"].get("points_count") or 0)
    except HTTPError as error:
        if error.code == 404:
            return 0
        raise
    except (URLError, ConnectionError, OSError) as error:
        raise RuntimeError(
            f"Cannot reach Qdrant at {QDRANT_URL}. Start it with: docker start qdrant"
        ) from error


def ensure_index(reindex: bool) -> None:
    count = 0 if reindex else qdrant_point_count()
    if count > 0:
        print(f"\n>>> Qdrant collection '{COLLECTION_NAME}' already has {count} points. Skipping indexing.")
        return

    if not EMBEDDINGS_PATH.exists():
        raise RuntimeError(
            f"{EMBEDDINGS_PATH} not found. Run 'python pipeline.py --full' once to create it."
        )
    run_module("index_qdrant")


def wait_for_api(server: subprocess.Popen, timeout: int = 180) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if server.poll() is not None:
            raise RuntimeError(
                "FastAPI exited during startup. Check the error above "
                "(common causes: missing ANTHROPIC_API_KEY in .env, Qdrant not running)."
            )
        try:
            with urlopen(f"{API_URL}/", timeout=2) as response:
                if response.status == 200:
                    return
        except (URLError, ConnectionError, OSError):
            time.sleep(1)
    raise RuntimeError("FastAPI did not start within the timeout period.")


def ask_sample_question() -> None:
    payload = json.dumps({"query": SAMPLE_QUESTION, "top_k": 10}).encode("utf-8")
    request = Request(
        f"{API_URL}/ask",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        with urlopen(request, timeout=120) as response:
            result = json.loads(response.read().decode("utf-8"))
    except HTTPError as error:
        details = error.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"The API returned HTTP {error.code}: {details}") from error

    print(f"\n>>> Sample question: {SAMPLE_QUESTION}")
    print(">>> Sample API response")
    print(json.dumps(result, indent=2, ensure_ascii=False))


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the Finance RAG system.")
    parser.add_argument("--full", action="store_true",
                        help="Rerun ingest, chunking, embed, and indexing.")
    parser.add_argument("--reindex", action="store_true",
                        help="Rebuild the Qdrant index from saved embeddings.")
    parser.add_argument("--no-sample", action="store_true",
                        help="Skip the sample question.")
    parser.add_argument("--index-only", action="store_true",
                        help="Make sure Qdrant is indexed, then exit without starting the API.")
    args = parser.parse_args()

    if args.full:
        for module in ("ingest", "chunking", "embed"):
            run_module(module)

    ensure_index(reindex=args.full or args.reindex)
    if args.index_only:
        return

    print("\n>>> Starting FastAPI")
    server = subprocess.Popen(
        [
            sys.executable, "-m", "uvicorn",
            "api:app",
            "--host", HOST,
            "--port", str(PORT),
        ],
        cwd=ROOT,
        env=environment(),
    )

    try:
        wait_for_api(server)
        print(f"API is running at {API_URL}")
        print(f"Interactive docs: {API_URL}/docs")
        if not args.no_sample:
            ask_sample_question()
        print("\nReady. Press Ctrl+C to stop the API.")
        server.wait()
    except KeyboardInterrupt:
        print("\nStopping API...")
    finally:
        if server.poll() is None:
            server.terminate()
            try:
                server.wait(timeout=10)
            except subprocess.TimeoutExpired:
                server.kill()


if __name__ == "__main__":
    main()