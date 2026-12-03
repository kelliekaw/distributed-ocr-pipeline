# Distributed OCR Pipeline (CSC611M Machine Project 2)

Extends the parallel OCR pipeline from Machine Project 1 into a distributed system: one **master node** that holds the images and several **worker nodes** that do the preprocessing and Tesseract OCR. The nodes talk only over TCP.

```
                 ┌──────────────── master node ────────────────┐
                 │ dataset/   TaskBoard (one Condition/lock)   │
                 │            PENDING → IN_PROGRESS → DONE     │
                 │ one handler thread per worker connection    │
                 └───────▲───────────────▲───────────────▲─────┘
              TCP        │               │               │
         ┌───────────────┴──┐   ┌────────┴─────────┐    ...
         │ worker node 1    │   │ worker node 2    │
         │  process 1 ◄─┐   │   │  process 1       │
         │  process 2   │   │   │  process 2       │
         │  shared: print lock, processed counter  │
         └──────────────────┘   └──────────────────┘
```

## Files

| File | What it does |
|---|---|
| `master.py` | Image queue server, task state tracking, failure handling, CSV output, accuracy report |
| `worker.py` | Starts `n_workers` processes; each connects to the master and processes images until told to shut down |
| `common/protocol.py` | Message framing (length-prefixed JSON header + raw image bytes) and config parsing |
| `common/ocr.py` | Preprocessing and Tesseract inference (from MP1) |
| `master_config.txt` / `worker_config.txt` | Config files from the spec |
| `docker/`, `docker-compose.yml` | Containers for the master and worker nodes |
| `benchmark.py` | Runs 1..N worker nodes and computes speedup and efficiency |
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
1. The worker crashes or its container is killed: its TCP connection closes, so the master's `recv` raises an error right away.
2. The worker hangs but stays connected: the socket has a `task_timeout` (default 120 s, set in `master_config.txt`) while the worker holds an image.
3. The machine disappears without closing the connection: TCP keepalive (10 s idle, then 3 probes 5 s apart) eventually raises an error.

**Worker node.** It runs `n_workers` OS processes (`multiprocessing`). They share a print lock and two counters (images processed, total OCR time), which are updated under `stats_lock`. Each process owns its own socket, so messages never interleave.

**Shutdown.** When the last image is `DONE`, `complete()` sets `all_done` and calls `notify_all()`. Every waiting handler then replies `SHUTDOWN`, and each worker process exits; the worker node joins its processes and prints a summary. The master writes the CSV, waits up to 15 s for all connections to close (force-closing any that don't), stops the server and exits.

## Running

### Option A: Docker (recommended; each container is a node)

```bash
docker compose up --build --scale worker=2          # 1 master + 2 worker nodes
docker compose cp master:/app/output/. ./output/    # get ocr_results.csv out
docker compose down
```

The dataset is copied into the **master image only**. The worker image contains code and Tesseract but no images, and no volumes are mounted. Each worker node uses `docker/worker_config.txt` (`master_host=master`, the Compose service name).

**Fault-tolerance demo:**
```bash
docker compose up --build --scale worker=2          # terminal 1
docker kill ocr-worker-2                            # terminal 2, while images are processing
```
The master log shows `FAILED` and `Reassigning N image(s) ...`. The run still finishes with 100 rows and `Images reassigned after failures: N` in the summary. With 100 images a run takes only a few seconds, so be quick, or put more images in `dataset/`.

### Option B: separate machines or VMs

Install Python 3, Tesseract, `pip install pytesseract pillow` on each worker machine. Copy the project to every machine, but put `dataset/` on the master only. Then:
- master: set `image_dir` and `port` in `master_config.txt` → `python master.py`
- each worker: set `master_host` to the master's IP in `worker_config.txt` → `python worker.py`

Open the port in the master's firewall.

### Option C: one machine (for development only)

Run `python master.py` in one terminal, then `python worker.py` in two others. This works, but it is **not** separate nodes, so don't use it for the report.

## Benchmarking

```bash
python benchmark.py --nodes 1,2,3,4 --runs 3 --cpus 2
```

Every worker node gets the same config (`n_workers=2`) and the same CPU limit. The script runs each node count `--runs` times after one warm-up run, takes the median, and writes `output/benchmark_results.csv` with S = T1/Tn and E = S/n. The time measured is from the first image handed out to the last result received; the master waits until every worker process has connected before handing out the first image.

When all containers run on one computer, they share its cores. Speedup stops growing once (nodes × CPUs per node) exceeds the number of cores you have. Point that out when you pick the optimal configuration.

## Other master output

At the end, the master prints the number of nodes and processes it saw, images per worker process, how many images were reassigned, how many duplicate results were rejected, the total time, and the character/word accuracy against `dataset/labels.txt`. It also saves this to `output/run_summary.json`.

## Tests

```bash
python -m unittest discover tests
```
