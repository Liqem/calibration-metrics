import os

# Draw plots off screen so the tests run the same on a laptop and in CI.
os.environ.setdefault("MPLBACKEND", "Agg")
