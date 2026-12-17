"""Diagnose why python-mip does not see Gurobi.

Run it with the SAME interpreter that runs campaign.py:

    python3 check_gurobi.py
"""

import glob
import os
import platform
import re
import sys

print("interpreter :", sys.executable)

try:
    import mip

    print("python-mip  :", mip.__version__, "at", os.path.dirname(mip.__file__))
except ImportError:
    print("python-mip  : NOT INSTALLED for this interpreter")
    sys.exit(1)

home = os.environ.get("GUROBI_HOME")
print("GUROBI_HOME :", home if home else "NOT SET")

# --- route 1: GUROBI_HOME -----------------------------------------------
if home:
    pattern = (
        r"gurobi([0-9]{2,3}).dll"
        if platform.system().lower().startswith("win")
        else r"libgurobi([0-9]{2,3})[.].*"
    )
    where = os.path.join(home, "bin" if platform.system().lower().startswith("win") else "lib")
    found = [
        f for f in glob.glob(os.path.join(where, "*")) if re.match(pattern, os.path.basename(f))
    ]
    print("  looked in :", where)
    print("  matches   :", found if found else "none -- wrong GUROBI_HOME, or no lib/ inside it")
    if not os.path.isdir(where):
        print("  NOTE      : that directory does not exist")
        sib = os.path.dirname(home.rstrip("/"))
        print("  sibling   :", glob.glob(os.path.join(sib, "*")) if os.path.isdir(sib) else "n/a")

# --- route 2: system loader ---------------------------------------------
from ctypes.util import find_library  # noqa: E402

hits = [
    v
    for v in ("120", "110", "100", "95", "91", "90")
    if find_library("gurobi" + v) is not None
]
print("find_library:", hits if hits else "none")
print("  (python-mip only probes two-digit names here: 60..10 10;")
print("   a Gurobi 11 or 12 library is invisible to this route)")

# --- route 3: gurobipy pip package --------------------------------------
import importlib.util  # noqa: E402

spec = importlib.util.find_spec("gurobipy")
if spec is None:
    print("gurobipy    : not installed for this interpreter")
else:
    import pathlib

    parent = pathlib.Path(spec.origin).parent
    ext = ".dll" if platform.system().lower().startswith("win") else ".so"
    libs = list(parent.glob("*" + ext)) + list(parent.glob("*.dylib"))
    print("gurobipy    :", parent)
    print("  libraries :", [p.name for p in libs] if libs else "none")

# --- verdict -------------------------------------------------------------
from mip.gurobi import has_gurobi, lib_path  # noqa: E402

print()
print("python-mip sees Gurobi:", has_gurobi)
print("library used          :", lib_path)

if has_gurobi:
    from mip import Model, BINARY, MAXIMIZE

    m = Model(sense=MAXIMIZE, solver_name="GUROBI")
    x = [m.add_var(var_type=BINARY) for _ in range(3)]
    m += x[0] + x[1] + x[2] <= 2
    m.objective = 3 * x[0] + 2 * x[1] + x[2]
    m.verbose = 0
    st = m.optimize()
    print("test solve            :", st, "obj =", m.objective_value)
