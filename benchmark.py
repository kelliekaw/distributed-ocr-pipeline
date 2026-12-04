"""Benchmark the pipeline with different numbers of worker nodes and worker
processes per node.

Run this on the MASTER node instead of master.py. For every run it starts the
master, tells you which worker command to run on how many worker nodes, waits
for the run to finish, and records the total processing time. For each
processes-per-node value it computes, from the median time of each node count:

    speedup     S = T1 / Tn
    efficiency  E = S / n

where T1 is the time with 1 worker node and the same processes per node.

Example (on server0, sweeping 1, 2, 4 and 8 processes per node):

    python3 benchmark.py --nodes 1,2 --procs 1,2,4,8 --runs 3 --image-dir /root/bigset

Each time it prints ">>> Start `python3 worker.py --n-workers P` on N worker
node(s) now", run exactly that command on that many worker nodes (server1, or
server1 and server2). The workers exit by themselves after each run.

For every processes-per-node value P it writes:
    output/benchmark_results_pP.csv   median time, S and E per node count
    output/benchmark_runs_pP.csv      every individual run
and merges all configurations into output/benchmark_all.csv. Each run's master
log is kept in output/benchmark_logs/. At the end it prints one table of every
nodes x processes configuration and the fastest one.
"""
import argparse
import csv
import json
import os
import statistics
import subprocess
import sys
import tempfile

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(BASE_DIR, "output")
LOG_DIR = os.path.join(OUTPUT_DIR, "benchmark_logs")
SUMMARY_FILE = os.path.join(OUTPUT_DIR, "run_summary.json")
# Per-configuration files are suffixed with the processes per node, so running
# again with a different --procs doesn't overwrite earlier results.
RESULTS_FILE = os.path.join(OUTPUT_DIR, "benchmark_results_p{procs}.csv")
RUNS_FILE = os.path.join(OUTPUT_DIR, "benchmark_runs_p{procs}.csv")
ALL_FILE = os.path.join(OUTPUT_DIR, "benchmark_all.csv")
ALL_HEADER = ["Worker Nodes", "Processes per Node", "Total Processes", "Images",
              "Median Time (ms)", "Images/s", "Speedup", "Efficiency"]
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tiff"}


def count_images(image_dir):
    return sum(os.path.splitext(f)[1].lower() in IMAGE_EXTENSIONS for f in os.listdir(image_dir))


def run_once(label, n_nodes, procs, config_path, log_path):
    """Start the master, wait for n_nodes x procs worker processes, and return
    the run summary the master writes when it finishes."""
    if os.path.exists(SUMMARY_FILE):
        os.remove(SUMMARY_FILE)  # so a failed run can't reuse an old summary

    print(f"\n=== {label}: {n_nodes} worker node(s) x {procs} process(es) ===")
    with open(log_path, "w", encoding="utf-8") as log:
        master = subprocess.Popen(
            [sys.executable, "-u", "master.py", "--config", config_path, "--quiet",
             "--min-workers", str(n_nodes * procs)],
            cwd=BASE_DIR, stdout=log, stderr=subprocess.STDOUT,
        )
        print(f">>> Start `python3 worker.py --n-workers {procs}` on {n_nodes} worker node(s) now. "
              "Waiting for the run to finish...")
        try:
            code = master.wait()
        except KeyboardInterrupt:
            master.terminate()
            master.wait()
            raise SystemExit("\nBenchmark cancelled.")

    if code != 0 or not os.path.exists(SUMMARY_FILE):
        raise SystemExit(f"Master failed (exit code {code}). See {log_path}")
    with open(SUMMARY_FILE, encoding="utf-8") as f:
        return json.load(f)


def check_run(summary, n_nodes, procs, n_images):
    """Return a reason the run isn't a valid measurement, or None if it is."""
    if summary["images"] != n_images:
        return f"only {summary['images']}/{n_images} images were processed"
    if len(summary["nodes"]) != n_nodes:
        return f"expected {n_nodes} worker node(s) but {len(summary['nodes'])} connected: {summary['nodes']}"
    if summary["worker_processes"] != n_nodes * procs:
        return (f"expected {n_nodes * procs} worker processes but {summary['worker_processes']} connected "
                f"(did every worker node run `worker.py --n-workers {procs}`?)")
    if summary["reassigned"]:
        return f"{summary['reassigned']} image(s) were reassigned after a failure"
    return None


def parse_counts(text, option):
    try:
        counts = sorted({int(v) for v in text.split(",") if v.strip()})
    except ValueError:
        raise SystemExit(f"{option} must be a comma-separated list of integers, got {text!r}")
    if not counts or counts[0] < 1:
        raise SystemExit(f"{option} values must be at least 1")
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--nodes", default="1,2", help="comma-separated worker node counts (must include 1)")
    parser.add_argument("--procs", required=True,
                        help="comma-separated worker processes per node, e.g. 2 or 1,2,4,8 "
                             "(passed to the workers as --n-workers)")
    parser.add_argument("--runs", type=int, default=3, help="measured runs per configuration")
    parser.add_argument("--image-dir", default=os.path.join(BASE_DIR, "dataset"),
                        help="images to process (a bigger set gives more reliable timings)")
    parser.add_argument("--port", type=int, default=5000)
    parser.add_argument("--warmup", action="store_true",
                        help="do one extra, discarded run before each processes-per-node sweep")
    args = parser.parse_args()

    node_counts = parse_counts(args.nodes, "--nodes")
    if node_counts[0] != 1:
        raise SystemExit("--nodes must include 1, since speedup is relative to T1")
    proc_counts = parse_counts(args.procs, "--procs")
    image_dir = os.path.abspath(args.image_dir)
    if not os.path.isdir(image_dir):
        raise SystemExit(f"Image directory not found: {image_dir}")
    n_images = count_images(image_dir)

    os.makedirs(LOG_DIR, exist_ok=True)
    config_path = os.path.join(tempfile.mkdtemp(), "master_config.txt")
    with open(config_path, "w", encoding="utf-8") as f:
        f.write(f"image_dir={image_dir}\nport={args.port}\n")

    total_runs = (args.runs * len(node_counts) + args.warmup) * len(proc_counts)
    print("----- Distributed OCR Benchmark -----")
    print(f"Images: {n_images} in {image_dir}")
    print(f"Worker node counts: {node_counts}")
    print(f"Processes per node: {proc_counts}")
    print(f"Runs: {total_runs} in total (you will start the workers for each one)")

    for procs in proc_counts:
        sweep(args, node_counts, procs, config_path, n_images)

    print_all()
    print("Note: ocr_results.csv now holds the last benchmark run.")


def sweep(args, node_counts, procs, config_path, n_images):
    """Measure every node count with `procs` processes per node."""
    print(f"\n##### {procs} process(es) per node #####")
    if args.warmup:
        run_once("Warm-up (discarded)", node_counts[-1], procs, config_path,
                 os.path.join(LOG_DIR, f"warmup_p{procs}.log"))

    # Cycle through the node counts on each pass so slow drift (other users on
    # the Proxmox host, thermal throttling) affects all of them equally.
    times = {n: [] for n in node_counts}
    runs = []
    for r in range(1, args.runs + 1):
        for n in node_counts:
            while True:
                label = f"Run {r}/{args.runs}"
                summary = run_once(label, n, procs, config_path,
                                   os.path.join(LOG_DIR, f"nodes{n}_p{procs}_run{r}.log"))
                problem = check_run(summary, n, procs, n_images)
                if problem is None:
                    break
                print(f"!!! Not a valid measurement: {problem}. Repeating this run.")
            times[n].append(summary["total_ms"])
            runs.append([n, procs, r, f"{summary['total_ms']:.0f}", " ".join(summary["nodes"])])
            print(f"{label}, {n} node(s): {summary['total_ms']:.0f} ms ({', '.join(summary['nodes'])})")

    runs_file = RUNS_FILE.format(procs=procs)
    results_file = RESULTS_FILE.format(procs=procs)
    with open(runs_file, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["Worker Nodes", "Processes per Node", "Run", "Total Time (ms)", "Nodes"])
        writer.writerows(runs)

    t1 = statistics.median(times[1])
    header = ["Worker Nodes", "Processes per Node", "Median Time (ms)", "Speedup", "Efficiency"]
    rows = []
    for n in node_counts:
        tn = statistics.median(times[n])
        speedup = t1 / tn
        rows.append([n, procs, f"{tn:.0f}", f"{speedup:.2f}", f"{speedup / n:.2f}"])
    with open(results_file, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)

    print()
    print("".join(f"{h:>20}" for h in header))
    for row in rows:
        print("".join(f"{v:>20}" for v in row))
    print(f"\nSummary written to {results_file}")
    print(f"Every run written to {runs_file}")
    update_all(node_counts, procs, n_images, times)


def update_all(node_counts, procs, n_images, times):
    """Merge this configuration into benchmark_all.csv (one row per
    nodes x processes). Speedup and efficiency stay relative to 1 node
    with the same processes per node."""
    merged = {}
    if os.path.exists(ALL_FILE):
        with open(ALL_FILE, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                merged[(int(row["Worker Nodes"]), int(row["Processes per Node"]))] = row
    t1 = statistics.median(times[1])
    for n in node_counts:
        tn = statistics.median(times[n])
        merged[(n, procs)] = dict(zip(ALL_HEADER, [
            n, procs, n * procs, n_images, f"{tn:.0f}", f"{n_images / (tn / 1000):.1f}",
            f"{t1 / tn:.2f}", f"{t1 / tn / n:.2f}"]))
    with open(ALL_FILE, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=ALL_HEADER)
        writer.writeheader()
        for key in sorted(merged):
            writer.writerow(merged[key])


def print_all():
    """Print every nodes x processes configuration in benchmark_all.csv and
    the fastest one. Throughput is compared because older rows may have been
    measured on a different image set."""
    with open(ALL_FILE, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    columns = ["Worker Nodes", "Processes per Node", "Images", "Median Time (ms)",
               "Images/s", "Speedup", "Efficiency"]
    print("\n----- All configurations (benchmark_all.csv) -----")
    print("".join(f"{c:>20}" for c in columns))
    for row in rows:
        print("".join(f"{row[c]:>20}" for c in columns))
    best = max(rows, key=lambda r: float(r["Images/s"]))
    print(f"\nFastest: {best['Worker Nodes']} node(s) x {best['Processes per Node']} process(es) per node "
          f"= {best['Images/s']} images/s ({best['Median Time (ms)']} ms for {best['Images']} images)")
    print(f"Written to {ALL_FILE}")


if __name__ == "__main__":
    main()