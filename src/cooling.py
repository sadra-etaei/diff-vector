"""Pause the work while the GPU is hot, so the 86 C guard of the run scripts is not reached. Changes timing only, no results."""
import os
import subprocess
import time

HOT, COOL, EVERY = 78, 70, 3.0             # degrees C, degrees C, seconds between looks
WORK, REST = float(os.environ.get("WORK_S", "1800")), float(os.environ.get("REST_S", "300"))      # a rest after every half hour of work
_last, paused, _began = 0.0, 0.0, time.time()


def temperature():
    r = subprocess.run(["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"], capture_output=True, text=True)
    return float(r.stdout.split()[0])


def cool():
    global _last, paused, _began
    if time.time() - _last < EVERY:
        return
    if time.time() - _began >= WORK:
        print(f"  [{time.strftime('%H:%M:%S')}] rest {REST / 60:.0f} min", flush=True)
        time.sleep(REST)
        paused += REST; _began = time.time()
    if temperature() >= HOT:
        t0 = time.time()
        while temperature() > COOL and time.time() - t0 < 600:
            time.sleep(3)
        paused += time.time() - t0
    _last = time.time()


def criterion():
    """For model.generate: looks at the temperature between tokens and never stops a text."""
    import torch
    from transformers import StoppingCriteria, StoppingCriteriaList

    class Cool(StoppingCriteria):
        def __call__(self, input_ids, scores, **kw):
            cool()
            return torch.zeros(input_ids.shape[0], dtype=torch.bool, device=input_ids.device)
    return StoppingCriteriaList([Cool()])
