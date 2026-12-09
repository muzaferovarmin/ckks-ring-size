"""B_noise at tighter validation targets from the existing time-to-target curves, and whether a 32k or 64k ring would win there.
Usage: python noise_vs_target.py time-to-target-fine.json"""
import json, math, sys
import numpy as np

curves = json.load(open(sys.argv[1]))
batches = sorted({c['batch'] for c in curves})
STEP = {16384: 1.775, 32768: 2.275, 65536: 3.675}  # series E, 20 -> 32 -> 1, clean repeat (mean of two runs)
best = {b: min(min(c['rmse']) for c in curves if c['batch'] == b and c['rmse']) for b in batches}
print('best RMSE per batch within 1,500 steps:', {b: round(v, 3) for b, v in best.items()})
for target in (9.40, 9.35, 9.311, 9.30, 9.29, 9.28, 9.27):
    K = {}
    for b in batches:
        hits = [next((i + 1 for i, v in enumerate(c['rmse']) if v <= target), None) for c in curves if c['batch'] == b]
        hits = [h for h in hits if h]
        if hits:
            K[b] = min(hits)
    if len(K) < len(batches):
        print(f'{target}: not reached by every batch within 1,500 steps ({sorted(set(batches) - set(K))})')
        continue
    x, y = np.array([1 / b for b in batches]), np.array([K[b] for b in batches], float)
    slope, k_min = np.polyfit(x, y, 1)
    b_noise = slope / k_min
    times = {n: K[n] * STEP[n] for n in STEP}  # full packing: batch = ring
    fastest = min(times, key=times.get)
    print(f'{target}: K {[K[b] for b in batches]}  B_noise {b_noise:8,.0f} rows  time to target at ring 16k/32k/64k '
          f'{times[16384]:5.0f} / {times[32768]:5.0f} / {times[65536]:5.0f} s  -> fastest ring {fastest:,}')
