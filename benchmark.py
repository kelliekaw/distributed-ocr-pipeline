"""Benchmark the pipeline with different numbers of worker nodes.

Every node uses the same configuration (docker/worker_config.txt and the same
CPU limit). For each node count the pipeline is run several times; the median
total time is used to compute speedup S = T1 / Tn and efficiency E = S / n.

  python benchmark.py --nodes 1,2,3,4 --runs 3            # Docker containers (real nodes)
  python benchmark.py --nodes 1,2,3 --runs 3 --local      # processes on this machine (testing only)

Writes output/benchmark_results.csv.
"""
import argparse
import csv
import json
import os
import statistics
import subprocess
import sys
import tempfile
import time

from common.protocol import load_config

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(BASE_DIR, "output")
BENCHMARK_FILE = os.path.join(OUTPUT_DIR, "benchmark_results.csv")
SUMMARY_FILE = os.path.join(OUTPUT_DIR, "run_summary.json")


def run_docker(n_nodes, procs_per_node, cpus):
    env = dict(os.environ, MIN_WORKERS=str(n_nodes * procs_per_node), WORKER_CPUS=str(cpus))
    compose = ["docker", "compose"]
    try:
        # Returns once the master and every worker container have exited
        subprocess.run(compose + ["up", "--no-build", "--scale", f"worker={n_nodes}"],
                       env=env, check=True, stdout=subprocess.DEVNULL)
        subprocess.run(compose + ["cp", "master:/app/output/.", OUTPUT_DIR], env=env, check=True,
                       stdout=subprocess.DEVNULL)
    finally:
        subprocess.run(compose + ["down"], env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    with open(SUMMARY_FILE, encoding="utf-8") as f:
        return json.load(f)


def run_local(n_nodes, procs_per_node, port):
    """Master + n worker.py processes on this machine. Not separate nodes, so
    use it only to check that the scripts work."""
    tmp = tempfile.mkdtemp()
    master_cfg = os.path.join(tmp, "master.txt")
    with open(master_cfg, "w") as f:
        f.write(f"image_dir={os.path.join(BASE_DIR, 'dataset')}\nport={port}\n")
    master = subprocess.Popen(
        [sys.executable, "master.py", "--config", master_cfg, "--quiet",
         "--min-workers", str(n_nodes * procs_per_node)],
        cwd=BASE_DIR, stdout=subprocess.DEVNULL)
    time.sleep(0.5)
    workers = []
    for i in range(n_nodes):
        cfg = os.path.join(tmp, f"worker{i}.txt")
        with open(cfg, "w") as f:
            f.write(f"master_host=127.0.0.1\nmaster_port={port}\n"
                    f"n_workers={procs_per_node}\nnode_name=local-node-{i + 1}\n")
        workers.append(subprocess.Popen([sys.executable, "worker.py", "--config", cfg],
                                        cwd=BASE_DIR, stdout=subprocess.DEVNULL))
    if master.wait() != 0:
        raise SystemExit("master failed")
    for w in workers:
        w.wait(timeout=30)
    with open(SUMMARY_FILE, encoding="utf-8") as f:
        return json.load(f)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--nodes", default="1,2,3", help="comma-separated worker node counts")
    parser.add_argument("--runs", type=int, default=3, help="runs per node count")
    parser.add_argument("--cpus", default="2", help="CPU limit per worker container (Docker mode)")
    parser.add_argument("--local", action="store_true", help="run nodes as local processes (testing only)")
    args = parser.parse_args()

    node_counts = sorted({int(n) for n in args.nodes.split(",")})
    if node_counts[0] != 1:
        raise SystemExit("--nodes must include 1, since speedup is relative to T1")
    procs = int(load_config(os.path.join(BASE_DIR, "docker", "worker_config.txt"))["n_workers"])
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    if not args.local:
        print("Building images...")
        subprocess.run(["docker", "compose", "build"], check=True)

    def run(n, port=5100):
        return run_local(n, procs, port) if args.local else run_docker(n, procs, args.cpus)

    print("Warm-up run (discarded)...")
    run(node_counts[-1])

    # Cycle through the node counts on each pass so slow drift affects all of them equally
    times = {n: [] for n in node_counts}
    for r in range(1, args.runs + 1):
        for n in node_counts:
            summary = run(n)
            times[n].append(summary["total_ms"])
            print(f"Run {r}/{args.runs}, {n} node(s) x {procs} process(es): "
                  f"{summary['total_ms']:.0f} ms, {summary['images']} images, nodes={len(summary['nodes'])}")

    t1 = statistics.median(times[1])
    header = ["Worker Nodes", "Processes per Node", "Median Time (ms)", "Speedup", "Efficiency"]
    rows = []
    for n in node_counts:
        tn = statistics.median(times[n])
        s = t1 / tn
        rows.append([n, procs, f"{tn:.0f}", f"{s:.2f}", f"{s / n:.2f}"])
    with open(BENCHMARK_FILE, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([header] + rows)

    print()
    print("".join(f"{h:>20}" for h in header))
    for row in rows:
        print("".join(f"{v:>20}" for v in row))
    print(f"\nResults written to {BENCHMARK_FILE}")
    if args.local:
        print("NOTE: --local runs every node on this machine. Use Docker mode for the report.")


if __name__ == "__main__":
    main()
