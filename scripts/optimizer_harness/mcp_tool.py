import sys
from pathlib import Path

if str(Path(__file__).resolve().parents[1]) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from shared_harness.mcp_tool import serve

if __name__ == "__main__":
    serve('optimizer configuration')
