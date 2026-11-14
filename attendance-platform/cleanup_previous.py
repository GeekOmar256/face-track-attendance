"""End stale Face Track processes from this exact installation before service start."""
import os
from pathlib import Path
import signal
import time

from restart_pi_service import matching_processes


def cleanup(root, wait_seconds=10):
    root = Path(root).resolve()
    for pid in matching_processes(root):
        try:
            os.kill(pid, signal.SIGTERM)
            print(f"Stopping old Face Track process {pid}", flush=True)
        except ProcessLookupError:
            pass
    deadline = time.monotonic() + wait_seconds
    while time.monotonic() < deadline:
        remaining = matching_processes(root)
        if not remaining:
            return
        time.sleep(.2)
    # Only exact app.py processes owned by this same user are eligible.
    for pid in matching_processes(root):
        try:
            os.kill(pid, signal.SIGKILL)
            print(f"Forced old Face Track process {pid} to exit", flush=True)
        except ProcessLookupError:
            pass
    if matching_processes(root):
        raise RuntimeError("An old Face Track process still holds this installation")


if __name__ == "__main__":
    cleanup(Path(__file__).resolve().parent)
