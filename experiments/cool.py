"""Go easy on the graphics card: breaks between batches, and stop before it gets too hot."""

import subprocess
import time

WARM, COOL, HOT = 72, 62, 82  # degrees: wait above WARM until below COOL, give up at HOT
SHARE = 0.5  # rest this part of the time worked
_last = [None]


def temperature():
    """Degrees, or None if there is no card we can ask."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader"], capture_output=True, text=True, timeout=10).stdout
        return float(out.split()[0])
    except (OSError, ValueError, IndexError, subprocess.TimeoutExpired):
        return None


def rest(ask=temperature, sleep=time.sleep, now=time.monotonic):
    """Call between batches. Changes no results, only when they come."""
    if _last[0] is not None:
        sleep(min(5, SHARE * (now() - _last[0])))
    t = ask()
    if t is not None and t >= HOT:
        raise SystemExit(f"Stopped: the graphics card is {t:.0f} degrees. What was saved can be continued later.")
    if t is not None and t > WARM:
        for _ in range(60):  # at most 5 minutes
            sleep(5)
            t = ask()
            if t is None or t < COOL:
                break
    _last[0] = now()
