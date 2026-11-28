import sys
import sys, time
import os; sys.path.insert(0, os.getcwd())
from streamlit.testing.v1 import AppTest
for target in sys.argv[1:]:
    t=time.time()
    if target.endswith(".py"):
        at=AppTest.from_file(os.path.abspath(target), default_timeout=120)
    else:
        at=AppTest.from_string(f"from speechprep.figures import render\nrender('{target}')", default_timeout=120)
    at.run()
    errs=[e.value for e in at.exception]+[w.body for w in at.warning if 'missing' in str(w.body)]
    print(target, "OK" if not errs else errs, round(time.time()-t,1),"s")
