"""Bounded runner for a single M1-I pipeline test (SIGABRT dump on hang)."""
import faulthandler, subprocess, sys, os
faulthandler.enable()
TEST = sys.argv[1]
TIMEOUT = int(sys.argv[2]) if len(sys.argv) > 2 else 90
p = subprocess.Popen([sys.executable, "-X", "faulthandler", "-m", "pytest",
    f"tests/test_m1i_pipeline_integration.py::{TEST}", "-x", "-q", "-s"],
    cwd=os.getcwd(), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
try:
    out, _ = p.communicate(timeout=TIMEOUT)
    print(out[-3000:])
    print("EXIT", p.returncode)
except subprocess.TimeoutExpired:
    p.send_signal(subprocess.SIGABRT)
    out, _ = p.communicate(timeout=15)
    print("TIMED OUT; dump tail:")
    print(out[-4000:])
