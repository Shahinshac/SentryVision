import os
import glob
import time
import yaml
import subprocess
from datetime import datetime, timedelta

ROOT = os.path.abspath(os.path.dirname(__file__))
RUNS_GLOB = os.path.join(ROOT, 'runs', 'detect', 'runs', '*')
LOG = os.path.join(ROOT, 'hourly_updates.log')
INTERVAL = 3600  # seconds


def latest_run():
    dirs = [d for d in glob.glob(RUNS_GLOB) if os.path.isdir(d)]
    if not dirs:
        return None
    dirs.sort(key=lambda p: os.path.getmtime(p), reverse=True)
    return dirs[0]


def read_args_yaml(run):
    p = os.path.join(run, 'args.yaml')
    if not os.path.exists(p):
        return {}
    try:
        with open(p, 'r') as f:
            return yaml.safe_load(f)
    except Exception:
        return {}


def read_results_csv(run):
    p = os.path.join(run, 'results.csv')
    if not os.path.exists(p):
        return []
    lines = [l.strip() for l in open(p, 'r', encoding='utf-8', errors='ignore') if l.strip()]
    return lines


def gpu_status():
    try:
        out = subprocess.check_output(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total", "--format=csv,noheader,nounits"], stderr=subprocess.DEVNULL)
        out = out.decode().strip().splitlines()
        stats = [tuple(int(x.strip()) for x in line.split(',')) for line in out if line.strip()]
        # return first GPU stats
        if stats:
            util, mem_used, mem_total = stats[0]
            return util, mem_used, mem_total
    except Exception:
        pass
    return None


def human_timedelta(seconds):
    return str(timedelta(seconds=int(round(seconds))))


def report():
    t = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    run = latest_run()
    if not run:
        s = f"{t} - No training run found."
        print(s)
        with open(LOG, 'a') as f:
            f.write(s + "\n")
        return

    args = read_args_yaml(run)
    total_epochs = args.get('epochs', None) or args.get('epochs', None) or 50
    results = read_results_csv(run)
    completed = 0
    last_metrics = ''
    if results:
        # if header present, skip header
        if results[0].lower().startswith('epoch'):
            rows = results[1:]
        else:
            rows = results
        completed = len(rows)
        if rows:
            last_metrics = rows[-1]

    start_time = datetime.fromtimestamp(os.path.getmtime(run))
    elapsed = (datetime.now() - start_time).total_seconds()

    avg_epoch = None
    if completed > 0:
        avg_epoch = elapsed / completed

    remaining = None
    if avg_epoch and total_epochs and completed < total_epochs:
        remaining = avg_epoch * (total_epochs - completed)

    gpu = gpu_status()
    gpu_str = f"GPU: {gpu[0]}% util, {gpu[1]}MiB/{gpu[2]}MiB" if gpu else "GPU: not available"

    s = f"[{t}] Run: {os.path.basename(run)} | Epochs: {completed}/{total_epochs} | "
    if remaining:
        s += f"ETA left: {human_timedelta(remaining)} | "
    s += gpu_str + (f" | Last: {last_metrics}" if last_metrics else " | No metrics yet")

    print(s)
    with open(LOG, 'a') as f:
        f.write(s + "\n")


if __name__ == '__main__':
    # immediate report
    report()
    # then hourly
    try:
        while True:
            time.sleep(INTERVAL)
            report()
    except KeyboardInterrupt:
        print('Hourly updater stopped by user')
