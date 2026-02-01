"""Monitor training run folder and finalize when best weights appear.
- Detects latest run under runs/detect/runs
- Waits for weights/best.pt
- Runs evaluation script: evaluate_model.py --weights <path>
- Exports model to ONNX via ultralytics export if available
- Saves a short report to models/trained/report.json
"""
import os, time, glob, json, subprocess
ROOT = os.path.abspath(os.path.dirname(__file__))
RUNS_GLOB = os.path.join(ROOT, 'runs', 'detect', 'runs', '*')
OUTPUT_DIR = os.path.join(ROOT, 'models', 'trained')
os.makedirs(OUTPUT_DIR, exist_ok=True)

POLL_INTERVAL = 30  # seconds

print('Monitoring training runs...')

def latest_run():
    dirs = [d for d in glob.glob(RUNS_GLOB) if os.path.isdir(d)]
    if not dirs:
        return None
    dirs.sort(key=lambda p: os.path.getmtime(p), reverse=True)
    return dirs[0]

run = latest_run()
if not run:
    print('No runs found. Exiting.')
    raise SystemExit(1)

print('Latest run:', run)
weights_dir = os.path.join(run, 'weights')
best_path = os.path.join(weights_dir, 'best.pt')
last_seen = None
print('Waiting for', best_path)

while True:
    if os.path.exists(best_path):
        print('Found best weights:', best_path)
        break
    # stop if run finished (presence of 'results.csv' or 'metrics.png')
    if os.path.exists(os.path.join(run, 'results.csv')):
        print('Results file found, checking weights...')
        if os.path.exists(best_path):
            break
    # print recent files
    now = time.time()
    mtime = os.path.getmtime(run)
    if last_seen is None or mtime != last_seen:
        last_seen = mtime
        print('Run modified at', time.ctime(mtime))
    time.sleep(POLL_INTERVAL)

# Evaluate
print('Running evaluation...')
try:
    subprocess.check_call([os.path.join(ROOT, '.venv_py311', 'Scripts', 'python.exe'), 'evaluate_model.py', '--weights', best_path])
except subprocess.CalledProcessError as e:
    print('Evaluation failed:', e)

# Export (ONNX)
print('Exporting model to ONNX...')
try:
    subprocess.check_call([os.path.join(ROOT, '.venv_py311', 'Scripts', 'python.exe'), '-m', 'ultralytics', 'export', '--weights', best_path, '--format', 'onnx'])
except subprocess.CalledProcessError as e:
    print('ONNX export failed:', e)

report = {
    'run': run,
    'best_weights': best_path,
    'evaluated': os.path.exists(os.path.join(OUTPUT_DIR, os.path.basename(best_path))),
    'timestamp': time.ctime()
}
with open(os.path.join(OUTPUT_DIR, 'report.json'), 'w') as f:
    json.dump(report, f, indent=2)

print('Done. Report saved to', os.path.join(OUTPUT_DIR, 'report.json'))
