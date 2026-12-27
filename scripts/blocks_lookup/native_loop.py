import sys
from pathlib import Path

if str(Path(__file__).resolve().parents[1]) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import time
from runtime import RUN
from search import Domain
from shared_harness.native_loop import main
from study import plan,load42,read as load,specpath as SPEC
from contextlib import contextmanager
now=time.ctime
@contextmanager
def oracle():
    table=load42()
    seen=set()
    def query(idx,t):
        assert idx not in seen and t==len(seen)+1 and t<=20
        seen.add(idx)
        return {'val_bpb':table[idx]}
    yield query


if __name__ == "__main__":
    main(RUN / "extra" / "native", lambda seed: Domain(seed, plan["design"]), oracle, now, load, SPEC)
