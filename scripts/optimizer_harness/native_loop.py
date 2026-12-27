import sys
from pathlib import Path

if str(Path(__file__).resolve().parents[1]) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from runtime import RUN
from search import Domain
from study import oracle, now, load, SPEC
from shared_harness.native_loop import main

if __name__ == "__main__":
    main(RUN / "native", Domain, oracle, now, load, SPEC)
