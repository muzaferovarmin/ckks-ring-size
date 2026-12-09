#!/usr/bin/env python3
"""Packing-density experiment for our trusted-reset design on the GPU (docs/DENSITY_EXPERIMENT.md).

One ciphertext ("ring") holds 16,384 rows: ring dimension 16,384, complex slots, two rows per slot. Same data throughout:
YearPrediction MSD, seed-7 split, the first `max_features` features. Series:
  A  batch size 1/16, 1/8, 1/4, 1/2, 1 ring on a 1-ring dataset: doubling the batch should halve the epoch time
  B  total rows 0.5 to 10 rings in 1/8-ring steps, plus n and n + 1 at 1, 2 and 5 rings; 1 ring per step: the time should
     only change when the rows need another ciphertext
  C  features 10 to 20, 1 ring of rows
  D  network: output layer only, then 8, 16, 32, 64, 128, 64-32, 128-64, 128-64-32 hidden units, 1 ring of rows
  E  ring dimension 16,384, 32,768, 65,536 with full packing (rows per step = rows per epoch = ring dimension, two rows per
     complex slot), networks 32 and 64 hidden units: are time and memory linear in the ring? (added 2026-11-16)
  F  batch 1 to 4 rings in 1/8-ring steps on a 4-ring dataset: series A continued past one ring; a step over b rows takes
     ceil(b / ring) ciphertexts (added 2026-11-16)
Defaults: 20 features, one hidden layer of 32 (tanh), 1 ring per step, 5 epochs, 2 runs per point (seed 7, runs 0 and 1).

  python scripts/density_experiment.py configs            writes experiments/density/<series>/<point>.json
  python scripts/density_experiment.py run [series...]    from the repo root: plaintext reference, then both encrypted runs
                                                          per point (skips finished ones), with resource sampling
  python scripts/density_experiment.py summary            results.json and one markdown table per series
"""
import glob, json, os, statistics, subprocess, sys, threading, time

RING = 16384
SERIES = ('A', 'B', 'C', 'D', 'E', 'F')
OUT = os.environ.get('DENSITY_OUT', 'artifacts/density')
GPU = os.environ.get('DENSITY_GPU', '0')  # GPU sampled for memory and utilisation
RUNS = (0, 1)
BASE = dict(
    dataset=dict(kind='yearprediction', path='data/YearPredictionMSD.txt', validation_fraction=0.2, feature_clip=4.0, degree=1,
                 max_features=20, max_train_rows=RING),
    hidden_layers=[32], activations=['tanh'], initialization_scale=0.125, quality_rmse=10.0, units='years',  # regression: MSE
    optimizer='nesterov', momentum=0.9, learning_rate=0.01, update_rows=RING, max_epochs=5, patience=5,
    seeds=[7], fhe_seeds=[7], fhe_repeats=len(RUNS), fhe_weights=['encrypted'], step_metrics=True,
    crypto=dict(ring_dim=16384, slots=8192, depth=4, scaling_mod_size=40, first_mod_size=50, complex=True))


def points():
    """(series, point name, changes to BASE: rows, batch, features, hidden)."""
    for k in (16, 8, 4, 2, 1):
        yield 'A', f'batch-{RING // k}', dict(batch=RING // k)
    for eighths in range(4, 81):
        yield 'B', f'rows-{eighths * RING // 8}', dict(rows=eighths * RING // 8, batch=RING)
    for k in (1, 2, 5):
        yield 'B', f'rows-{k * RING + 1}', dict(rows=k * RING + 1, batch=RING)  # n + 1 at a ring boundary (n is on the grid)
    for features in range(10, 21):
        yield 'C', f'features-{features}', dict(features=features)
    for hidden in ([], [8], [16], [32], [64], [128], [64, 32], [128, 64], [128, 64, 32]):
        yield 'D', 'net-' + ('-'.join(map(str, hidden)) or 'linear'), dict(hidden=hidden)
    # 128-64-32 peaked at 47 GB at ring 16,384, so about 190 GB at 65,536 if memory is linear: the 64-unit net (14 GB) is the
    # largest that fits one H100 at every ring.
    for hidden in ([32], [64]):
        for ring in (16384, 32768, 65536):
            yield 'E', f'ring-{ring}-net-{hidden[0]}', dict(ring=ring, rows=ring, batch=ring, hidden=hidden)
    for eighths in range(8, 33):
        yield 'F', f'batch-{eighths * RING // 8}', dict(rows=4 * RING, batch=eighths * RING // 8)


def config(series, name, changes):
    c = json.loads(json.dumps(BASE))
    c['name'] = f'density-{series}-{name}'
    c['dataset']['max_train_rows'] = changes.get('rows', RING)
    c['dataset']['max_features'] = changes.get('features', 20)
    c['update_rows'] = changes.get('batch', RING)
    c['hidden_layers'] = changes.get('hidden', BASE['hidden_layers'])
    if 'ring' in changes:  # complex slots: ring / 2 slots, two rows each
        c['crypto'].update(ring_dim=changes['ring'], slots=changes['ring'] // 2)
    return c


def write_configs():
    for series, name, changes in points():
        path = f'experiments/density/{series}/{name}.json'
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, 'w') as handle:
            json.dump(config(series, name, changes), handle, indent=1)
            handle.write('\n')
    print(sum(1 for _ in points()), 'points written to experiments/density/')


def sampler(path, stop):
    """Every 2 s: time, GPU memory (MiB) and utilisation (%), host CPU busy (%), host RAM used (GiB)."""
    def cpu_times():
        fields = [int(v) for v in open('/proc/stat').readline().split()[1:]]
        return sum(fields), fields[3] + fields[4]
    total0, idle0 = cpu_times()
    with open(path, 'w') as out:
        while not stop.wait(2):
            gpu = subprocess.run(['nvidia-smi', f'--id={GPU}', '--query-gpu=memory.used,utilization.gpu', '--format=csv,noheader,nounits'],
                                 capture_output=True, text=True).stdout.strip().replace(' ', '')
            total, idle = cpu_times()
            busy = 100 * (1 - (idle - idle0) / max(1, total - total0))
            total0, idle0 = total, idle
            meminfo = dict(line.split(':') for line in open('/proc/meminfo'))
            used = (int(meminfo['MemTotal'].split()[0]) - int(meminfo['MemAvailable'].split()[0])) / 2**20
            out.write(f'{time.time():.1f},{gpu},{busy:.1f},{used:.2f}\n')
            out.flush()


def result_files(root):
    return sorted(f for f in glob.glob(f'{root}/*/fhe-*.json') if not f.endswith(('.profile.json', 'progress.json'))
                  and 'failed' not in os.path.basename(f))


def run(selected):
    # Defaults for one host; any of these can be overridden from the environment (RAY_ADDRESS: a running `ray start --head`).
    env = dict(FHE_STORAGE_BACKEND='local', FHE_DATA_DIR=os.path.abspath('artifacts/fhe-data'),
               FHE_FIDESLIB_EXECUTABLE=os.path.abspath('build/heferl-fides/heferl-fides-worker'),
               FHE_NN_TRUSTED_EXECUTABLE=os.path.abspath('build/heferl-trusted/heferl-trusted-reset'),
               FHE_NN_TRUSTED_PROCESSES='16', FHE_NN_TRUSTED_THREADS='1')
    env.update(os.environ)
    os.makedirs(OUT, exist_ok=True)
    log = open(f'{OUT}/density.log', 'a')
    note = lambda text: (log.write(time.strftime('%Y-%m-%d %H:%M:%S ') + text + '\n'), log.flush())
    for series, name, _ in points():
        if series not in selected:
            continue
        cfg, root = f'experiments/density/{series}/{name}.json', f'{OUT}/{series}/{name}'
        os.makedirs(root, exist_ok=True)
        done = {json.load(open(f)).get('repeat') for f in result_files(root)}
        if all(r in done for r in RUNS):
            continue
        if not glob.glob(f'{root}/*/selection.json'):
            subprocess.run([sys.executable, '-m', 'heferl.nn_benchmark', 'plaintext', '--config', cfg, '--output', root],
                           env=env, stdout=open(f'{root}/plaintext.log', 'w'), stderr=subprocess.STDOUT)
        for r in RUNS:
            if r in done:
                continue
            note(f'start {series} {name} run {r}')
            stop = threading.Event()
            thread = threading.Thread(target=sampler, args=(f'{root}/resources-r{r}.csv', stop))
            thread.start()
            started = time.time()
            code = subprocess.run([sys.executable, '-m', 'heferl.nn_benchmark', 'fhe', '--config', cfg, '--output', root, '--seed', '7',
                                   '--run', str(r), '--activation', 'tanh', '--residency', 'windowed', '--window-batches', '1',
                                   '--workers', '1', '--no-input-cache'],
                                  env=env, stdout=open(f'{root}/fhe-r{r}.log', 'w'), stderr=subprocess.STDOUT).returncode
            stop.set()
            thread.join()
            note(f'{"done" if code == 0 else "FAILED"} {series} {name} run {r} after {time.time() - started:.0f} s')
    note('DENSITY_DONE')


def summarize():
    rows = []
    for series, name, changes in points():
        root = f'{OUT}/{series}/{name}'
        for path in result_files(root):
            d = json.load(open(path))
            c = config(series, name, changes)
            n, features, comm, enc = c['dataset']['max_train_rows'], c['dataset']['max_features'], d.get('comm', {}), d.get('encryption', {})
            steps = d.get('steps') or []
            res = f"{root}/resources-r{d.get('repeat')}.csv"
            samples = [line.split(',') for line in open(res)] if os.path.exists(res) else []
            rows.append(dict(
                series=series, point=name, run=d.get('repeat'), rows=n, rings=n / RING, batch=c['update_rows'], features=features,
                hidden=c['hidden_layers'], parameters=d.get('parameter_count'),
                epoch_seconds=d.get('epoch_median_seconds'), warm_epoch_seconds=d.get('warm_epoch_median_seconds'),
                steps_per_epoch=comm.get('optimizer_steps', 0) / max(1, comm.get('epochs', 1)),
                step_seconds=statistics.median(s['seconds'] for s in steps) if steps else None,
                e2e_seconds=d.get('e2e_seconds'), input_encryption_seconds=d.get('input_encryption_seconds'),
                feature_plain_bytes=n * features * 8, feature_ciphertexts=enc.get('total_ciphertexts'), feature_cipher_bytes=enc.get('total_bytes'),
                weight_plain_bytes=(d.get('parameter_count') or 0) * 8, weight_upload_bytes_per_step=comm.get('weight_upload_bytes', 0) / max(1, comm.get('optimizer_steps', 1)),
                gradient_download_bytes_per_step=comm.get('gradient_download_bytes', 0) / max(1, comm.get('optimizer_steps', 1)),
                to_owner_bytes=comm.get('to_owner_bytes'), to_gpu_bytes=comm.get('to_gpu_bytes'), bytes_per_step=comm.get('bytes_per_step'),
                trusted_resets=d.get('trusted_resets'), gpu_peak_mib=d.get('gpu_peak_mib'),
                sampled_gpu_peak_mib=max((int(s[1]) for s in samples), default=None),
                sampled_gpu_util_mean=statistics.mean(float(s[2]) for s in samples) if samples else None,
                sampled_cpu_busy_mean=statistics.mean(float(s[3]) for s in samples) if samples else None,
                sampled_ram_peak_gib=max((float(s[4]) for s in samples), default=None),
                max_parameter_error=d.get('maximum_parameter_error'), test=d.get('test')))
    json.dump(rows, open(f'{OUT}/results.json', 'w'), indent=1)
    mb = lambda v: '-' if v is None else f'{v / 1e6:.1f}'
    for series in SERIES:
        part = [r for r in rows if r['series'] == series]
        if not part:
            continue
        print(f'\n### Series {series}\n')
        print('| point | run | rows | batch | features | hidden | steps/epoch | epoch s | step s | features plain / encrypted MB (cts) | '
              'weights plain / encrypted per step MB | gradients per step MB | GPU peak MiB |')
        print('|---|---|---|---|---|---|---|---|---|---|---|---|---|')
        for r in part:
            print(f"| {r['point']} | {r['run']} | {r['rows']} | {r['batch']} | {r['features']} | {r['hidden'] or 'linear'} | {r['steps_per_epoch']:.0f} | "
                  f"{r['epoch_seconds'] or 0:.2f} | {r['step_seconds'] or 0:.2f} | {mb(r['feature_plain_bytes'])} / {mb(r['feature_cipher_bytes'])} "
                  f"({r['feature_ciphertexts']}) | {mb(r['weight_plain_bytes'])} / {mb(r['weight_upload_bytes_per_step'])} | "
                  f"{mb(r['gradient_download_bytes_per_step'])} | {r['sampled_gpu_peak_mib']} |")


if __name__ == '__main__':
    command = sys.argv[1] if len(sys.argv) > 1 else ''
    if command == 'configs':
        write_configs()
    elif command == 'run':
        sys.path.insert(0, 'src')
        os.makedirs(OUT, exist_ok=True)
        run(set(sys.argv[2:]) or set(SERIES))
    elif command == 'summary':
        summarize()
    else:
        sys.exit(__doc__)
