# Distributed OCR Pipeline (CSC611M Machine Project 2)

Extends the parallel OCR pipeline from Machine Project 1 into a distributed system: one **master node** that holds the images and several **worker nodes** that do the preprocessing and Tesseract OCR. The nodes talk only over TCP.

Deployed on three CCSCloud2 (Proxmox VE) containers:

| Container | Role |
|---|---|
| `csc611m-08-server0` | Master (only node with `dataset/`) |
| `csc611m-08-server1` | Worker node 1 |
| `csc611m-08-server2` | Worker node 2 |

```
                 ┌──────────────── master node ────────────────┐
                 │ dataset/   TaskBoard (one Condition/lock)   │
                 │            PENDING → IN_PROGRESS → DONE     │
                 │ one handler thread per worker connection    │
                 └───────▲───────────────────────────────▲─────┘
              TCP        │                               │
         ┌───────────────┴──────────┐   ┌────────────────┴─────────┐
         │ worker node 1            │   │ worker node 2            │
         │  process 1, process 2    │   │  process 1, process 2    │
         │  shared: print lock,     │   │  shared: print lock,     │
         │  processed counter       │   │  processed counter       │
         └──────────────────────────┘   └──────────────────────────┘
```

## Files

| File | What it does |
|---|---|
| `master.py` | Image queue server, task state tracking, failure handling, CSV output, accuracy report |
| `worker.py` | Starts `n_workers` processes; each connects to the master and processes images until told to shut down |
| `common/protocol.py` | Message framing (length-prefixed JSON header + raw image bytes) and config parsing |
| `common/ocr.py` | Preprocessing and Tesseract inference (from MP1) |
| `master_config.txt` / `worker_config.txt` | Config files from the spec |
| `benchmark.py` | Runs the master repeatedly for every worker-node count and processes-per-node value, and computes speedup and efficiency |
| `make_dataset.py` | Copies `dataset/` N times (with labels) to make a larger set for benchmarking and the fault-tolerance demo |
| `tests/test_taskboard.py` | Unit tests for the master's shared state (reassignment, exactly-once, no deadlock) |

## Protocol

Each worker process keeps one TCP connection open to the master:

```
worker → HELLO {node, proc}          master → WELCOME {worker_id}
worker → GET_TASK                    master → TASK {task_id, filename} + PNG bytes
                                       or     SHUTDOWN (when every image is DONE)
worker → RESULT {task_id, text, processing_time_ms}
                                     master → ACK {accepted}
```

Every frame is `[4-byte length][JSON header][payload]`. JSON is used instead of pickle, because unpickling data from a socket can run arbitrary code.

## Synchronization and fault tolerance

**Master node.** All shared state (the task table, the pending queue and the results) lives in `TaskBoard` and is guarded by a single `threading.Condition`:

- `get_task()` hands out the next pending image. If nothing is pending but some images are still in progress, the handler **waits** on the condition instead of telling the worker to stop, because an in-progress image may still come back for reassignment.
- `complete()` accepts a result only if the image is not already `DONE`. That guarantees each image appears exactly once, even if a worker presumed dead sends its result late.
- `release_worker()` runs whenever a worker's connection ends abnormally. It puts that worker's in-progress images back at the front of the queue and calls `notify_all()`.

**How a failed worker is detected:**
1. The worker process crashes or is killed: its TCP connection closes, so the master's `recv` raises an error right away.
2. The worker hangs but stays connected: the socket has a `task_timeout` (default 120 s, set in `master_config.txt`) while the worker holds an image.
3. The whole node disappears without closing the connection (e.g. stopped in Proxmox): TCP keepalive (10 s idle, then 3 probes 5 s apart) raises an error after about 25 s.

**Worker node.** It runs `n_workers` OS processes (`multiprocessing`). They share a print lock and two counters (images processed, total OCR time), which are updated under `stats_lock`. Each process owns its own socket, so messages never interleave. Before asking for each task, a process checks that its parent `worker.py` is still alive (its parent PID is unchanged and `multiprocessing.parent_process().is_alive()`); if the parent was killed, even with SIGKILL, the process disconnects and exits instead of running orphaned.

**Shutdown.** When the last image is `DONE`, `complete()` sets `all_done` and calls `notify_all()`. Every waiting handler then replies `SHUTDOWN`, and each worker process exits; the worker node joins its processes and prints a summary. The master writes the CSV, waits up to 15 s for all connections to close (force-closing any that don't), stops the server and exits.

## Setup (every container)

```bash
apt update
apt install -y git python3 python3-pip tesseract-ocr
pip3 install --break-system-packages pytesseract pillow
git clone https://github.com/kelliekaw/distributed-ocr-pipeline mp2 && cd mp2
```

On the **worker** containers, delete the images so only the master has them: `rm -rf dataset`.

Configure:
- **Master** — `master_config.txt`: `image_dir=dataset`, `port=5000`
- **Workers** — `worker_config.txt`: `master_host=<master IP from hostname -I>`, `master_port=5000`, `n_workers=<nproc>`

Use the same `n_workers` on every worker node.

## Running

1. Master: `python3 master.py` (optionally `--min-workers N` to wait for N worker processes before starting)
2. Each worker: `python3 worker.py` (optionally `--n-workers N` to override `n_workers` from `worker_config.txt` without editing it)

The workers exit by themselves when the master finishes. Results are in `output/ocr_results.csv` on the master.

### Fault-tolerance demo

Use a larger image set so the run lasts long enough to interrupt. Every step runs on the master (server0) unless noted.

1. Build the big set: `python3 make_dataset.py --copies 20 --out /root/bigset` (2000 images).
2. Point a config at it: `printf 'image_dir=/root/bigset\nport=5000\n' > /root/bigset_config.txt`
3. Start the master and wait for all 4 worker processes: `python3 master.py --config /root/bigset_config.txt --min-workers 4 | tee output/fault_tolerance_demo.log`
4. On server1 and server2: `python3 worker.py --n-workers 2`
5. Mid-run, stop server2 with **Stop** in Proxmox (or `pkill -9 -f worker.py` on it). Within about 25 s the master logs `FAILED` and `Reassigning N image(s) ...`, and server1 finishes the rest.
6. Check the summary shows `Total Images Processed: 2000 / 2000` and `Images reassigned after failures: N`, then verify the CSV:

```bash
tail -n +2 output/ocr_results.csv | cut -d, -f2 | sort | uniq -d | wc -l   # 0 (no duplicates)
tail -n +2 output/ocr_results.csv | wc -l                                  # 2000 (image count)
```

These line-based checks assume each extracted text is on one line, which holds for this dataset. Afterwards, run `python3 master.py` on the normal dataset again so `ocr_results.csv` holds the 100-image results.

Killing only the parent `worker.py` (`kill -9 <pid>`) also works now: its child processes notice the parent is gone, finish their current image and disconnect.

## Benchmarking

Build the large set first (step 1 above); 100 images finish in about 2 s, which is too short for stable timings. Then run on the master instead of `master.py`:

```bash
python3 benchmark.py --nodes 1,2 --procs 1,2,4,8 --runs 3 --image-dir /root/bigset
```

`--procs` takes one value or a comma-separated list. For each processes-per-node value it runs the full node-count sweep (a discarded warm-up first if `--warmup` is given, then `--runs` passes cycling through the node counts). Before each run it prints the exact command, e.g. ``>>> Start `python3 worker.py --n-workers 4` on 2 worker node(s) now``; run it on that many worker nodes, so you never edit `worker_config.txt` between runs. Runs where the wrong number of nodes or processes connected, or an image had to be reassigned, are discarded and repeated. It writes:
- `output/benchmark_results_p<procs>.csv`: median time, S = T1/Tn and E = S/n per node count (T1 = 1 node with the same processes per node)
- `output/benchmark_runs_p<procs>.csv`: every individual run
- `output/benchmark_all.csv`: every nodes × processes configuration measured so far, with throughput (images/s), S and E
- `output/benchmark_logs/`: the master log of each run

At the end it prints one table of every configuration and the fastest one. Each benchmark run overwrites `ocr_results.csv`, so run `master.py` on the normal dataset again afterwards.

## Other master output

At the end, the master prints the number of nodes and processes it saw, images per worker process, how many images were reassigned, how many duplicate results were rejected, the total time, and the character/word accuracy against `dataset/labels.txt`. It also saves this to `output/run_summary.json`.

## Tests

```bash
python3 -m unittest discover tests
```
