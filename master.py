"""Master node of the distributed OCR pipeline.

The master is the only node with access to the images. It listens on a TCP
port, hands out one image at a time to each connected worker process, tracks
every image as PENDING / IN_PROGRESS / DONE, reassigns the images of workers
that fail or disconnect, and writes output/ocr_results.csv once every image is
DONE. Then it tells every worker to shut down and exits.

Usage: python master.py [--config master_config.txt] [--min-workers N]
"""
import argparse
import collections
import csv
import json
import os
import socket
import socketserver
import sys
import threading
import time

from common.protocol import ConnectionClosed, enable_keepalive, load_config, recv_msg, send_msg

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(BASE_DIR, "output")
OUTPUT_FILE = os.path.join(OUTPUT_DIR, "ocr_results.csv")
SUMMARY_FILE = os.path.join(OUTPUT_DIR, "run_summary.json")
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tiff"}

PENDING, IN_PROGRESS, DONE = "PENDING", "IN_PROGRESS", "DONE"

# The console is shared by every handler thread. print() writes the text and
# the newline separately, so without a lock two threads' lines can merge.
_print_lock = threading.Lock()
_start = time.perf_counter()


def log(message):
    with _print_lock:
        print(f"[master {time.perf_counter() - _start:8.2f}s] {message}", flush=True)


class TaskBoard:
    """All shared state on the master, guarded by one Condition.

    One lock (inside the Condition) protects the task table, the pending queue
    and the results, so a state change is always seen as a whole. Handler
    threads wait on the Condition when nothing is pending but some images are
    still IN_PROGRESS, because those images may still come back for
    reassignment if their worker fails.
    """

    def __init__(self, filenames, min_workers=1):
        self.cond = threading.Condition()
        self.tasks = {
            task_id: {"filename": name, "state": PENDING, "worker": None, "attempts": 0}
            for task_id, name in enumerate(filenames, start=1)
        }
        self.pending = collections.deque(self.tasks)
        self.results = {}                             # task_id -> result dict
        self.done_count = 0
        self.min_workers = min_workers
        self.registered = 0
        self.first_dispatch = None
        self.last_done = None
        self.reassigned = 0
        self.duplicates_rejected = 0
        self.all_done = threading.Event()
        if not self.tasks:
            self.all_done.set()

    def register_worker(self):
        with self.cond:
            self.registered += 1
            # Wake handlers that are waiting for enough workers to join
            self.cond.notify_all()

    def unregister_worker(self):
        """A registered worker disconnected. Without this, a process that
        connects and leaves before the first dispatch would still count
        towards min_workers and could start a benchmark run too early."""
        with self.cond:
            self.registered -= 1

    def get_task(self, worker_id):
        """Block until a task is available. Returns (task_id, filename), or
        None when every image is DONE and the worker should shut down."""
        with self.cond:
            while True:
                if self.done_count == len(self.tasks):
                    return None
                # For benchmarking: hold back the first task until the expected
                # number of worker processes is connected, so no node gets a
                # head start. After the first dispatch this no longer applies.
                ready = self.first_dispatch is not None or self.registered >= self.min_workers
                if ready and self.pending:
                    task_id = self.pending.popleft()
                    task = self.tasks[task_id]
                    task["state"] = IN_PROGRESS
                    task["worker"] = worker_id
                    task["attempts"] += 1
                    if self.first_dispatch is None:
                        self.first_dispatch = time.perf_counter()
                    return task_id, task["filename"]
                # The timeout is only a safety net; notify_all() normally wakes us.
                self.cond.wait(timeout=1.0)

    def complete(self, worker_id, task_id, text, processing_time_ms, error=None):
        """Record a result. Returns False if the image was already DONE, which
        guarantees each image appears exactly once in the output."""
        with self.cond:
            task = self.tasks.get(task_id)
            if task is None:
                return False
            if task["state"] == DONE:
                self.duplicates_rejected += 1
                return False
            if task["state"] == PENDING:
                # It was requeued after a presumed failure but nobody has taken
                # it yet. The result is valid, so take it out of the queue.
                try:
                    self.pending.remove(task_id)
                except ValueError:
                    pass
            # If it is IN_PROGRESS on another worker after a reassignment, this
            # result wins and the other worker's later result is rejected above.
            task["state"] = DONE
            task["worker"] = worker_id
            self.results[task_id] = {
                "filename": task["filename"],
                "text": text,
                "processing_time_ms": processing_time_ms,
                "worker": worker_id,
                "error": error,
            }
            self.done_count += 1
            if self.done_count == len(self.tasks):
                self.last_done = time.perf_counter()
                self.all_done.set()
            self.cond.notify_all()
            return True

    def release_worker(self, worker_id):
        """Put every IN_PROGRESS image of a failed worker back at the front of
        the queue. Returns the filenames that were requeued."""
        with self.cond:
            requeued = []
            for task_id, task in self.tasks.items():
                if task["state"] == IN_PROGRESS and task["worker"] == worker_id:
                    task["state"] = PENDING
                    task["worker"] = None
                    requeued.append(task_id)
            for task_id in reversed(requeued):
                self.pending.appendleft(task_id)
            self.reassigned += len(requeued)
            if requeued:
                self.cond.notify_all()
            return [self.tasks[t]["filename"] for t in requeued]

    def counts(self):
        with self.cond:
            states = collections.Counter(t["state"] for t in self.tasks.values())
            return states[PENDING], states[IN_PROGRESS], states[DONE]


class WorkerHandler(socketserver.BaseRequestHandler):
    """One thread per connected worker process. The socket is only used by
    this thread, so messages on it never interleave."""

    def handle(self):
        server = self.server
        sock = self.request
        enable_keepalive(sock)
        peer = "%s:%d" % self.client_address
        worker_id = None
        registered = False
        with server.conn_lock:
            server.connections.add(sock)
        try:
            header, _ = recv_msg(sock)
            if header.get("type") != "HELLO":
                log(f"{peer}: expected HELLO, got {header.get('type')}; closing")
                return
            with server.conn_lock:
                server.next_worker_id += 1
                worker_id = f"{header.get('node', peer)}/p{header.get('proc', '?')}"
                # Unique even if two processes report the same name
                worker_id = f"{worker_id}#{server.next_worker_id}"
                server.nodes.add(header.get("node", peer))
            send_msg(sock, {"type": "WELCOME", "worker_id": worker_id})
            server.board.register_worker()
            registered = True
            log(f"{worker_id} connected from {peer}")
            self.serve(sock, worker_id)
        except (ConnectionClosed, ConnectionError, socket.timeout, OSError, ValueError) as error:
            if worker_id is None:
                log(f"{peer}: connection failed before registering ({error})")
            elif not server.board.all_done.is_set():
                log(f"{worker_id} FAILED: {type(error).__name__}: {error}")
        finally:
            if registered:
                server.board.unregister_worker()
            if worker_id is not None:
                lost = server.board.release_worker(worker_id)
                if lost:
                    p, i, d = server.board.counts()
                    log(f"Reassigning {len(lost)} image(s) from {worker_id}: {', '.join(lost)} "
                        f"(pending={p}, in_progress={i}, done={d})")
            with server.conn_lock:
                server.connections.discard(sock)

    def serve(self, sock, worker_id):
        server = self.server
        board = server.board
        while True:
            sock.settimeout(None)  # an idle worker may wait as long as it likes
            header, _ = recv_msg(sock)
            if header.get("type") != "GET_TASK":
                raise ValueError(f"unexpected message {header.get('type')}")

            task = board.get_task(worker_id)
            if task is None:
                send_msg(sock, {"type": "SHUTDOWN"})
                log(f"{worker_id} told to shut down")
                return
            task_id, filename = task

            # Read from disk outside the lock so other handlers aren't blocked
            try:
                with open(os.path.join(server.image_dir, filename), "rb") as f:
                    data = f.read()
            except OSError as error:
                # Keep a row so the CSV still accounts for every image
                log(f"Could not read {filename}: {error}")
                board.complete(worker_id, task_id, "", 0.0, error=str(error))
                continue

            send_msg(sock, {"type": "TASK", "task_id": task_id, "filename": filename}, data)

            # A worker that hangs without disconnecting is treated as failed
            # once it has held an image for longer than task_timeout.
            sock.settimeout(server.task_timeout)
            header, _ = recv_msg(sock)
            if header.get("type") != "RESULT" or header.get("task_id") != task_id:
                raise ValueError(f"expected RESULT for task {task_id}, got {header}")

            accepted = board.complete(
                worker_id, task_id,
                header.get("text", ""),
                float(header.get("processing_time_ms", 0.0)),
                header.get("error"),
            )
            send_msg(sock, {"type": "ACK", "accepted": accepted})
            if accepted:
                with server.conn_lock:
                    server.per_worker[worker_id] += 1
                if server.verbose:
                    _, _, done = board.counts()
                    log(f"[{done}/{len(board.tasks)}] {filename} by {worker_id} "
                        f"in {header.get('processing_time_ms', 0):.0f} ms: {header.get('text', '')!r}")
            else:
                log(f"Rejected duplicate result for {filename} from {worker_id}")


class MasterServer(socketserver.ThreadingTCPServer):
    allow_reuse_address = True
    daemon_threads = True  # we join handlers ourselves, with a time limit


def find_images(image_dir):
    return sorted(
        name for name in os.listdir(image_dir)
        if os.path.splitext(name)[1].lower() in IMAGE_EXTENSIONS
    )


def write_csv(results):
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    rows = sorted(results.values(), key=lambda r: r["filename"])
    with open(OUTPUT_FILE, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["ID", "Image Filename", "Extracted Text", "Processing Time (ms)"])
        for idx, r in enumerate(rows, start=1):
            writer.writerow([idx, r["filename"], r["text"], f"{r['processing_time_ms']:.2f}"])
    log(f"Results written to {OUTPUT_FILE}")


def load_labels(image_dir):
    labels_file = os.path.join(image_dir, "labels.txt")
    if not os.path.exists(labels_file):
        return {}
    with open(labels_file, "r", encoding="utf-8") as f:
        return {row["filename"]: row["word"] for row in csv.DictReader(f)}


def edit_distance(s1, s2):
    s1, s2 = s1.lower(), s2.lower()
    prev = list(range(len(s2) + 1))
    for i in range(1, len(s1) + 1):
        cur = [i] + [0] * len(s2)
        for j in range(1, len(s2) + 1):
            cost = 0 if s1[i - 1] == s2[j - 1] else 1
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost)
        prev = cur
    return prev[-1]


def accuracy_report(results, labels):
    total_chars = total_errors = correct_words = labeled = 0
    for r in results.values():
        if r["filename"] not in labels:
            continue
        labeled += 1
        ref = "".join(c for c in labels[r["filename"]] if c.isalnum())
        got = "".join(c for c in r["text"] if c.isalnum())
        total_chars += len(ref)
        total_errors += edit_distance(got, ref)
        correct_words += got.lower() == ref.lower()
    char_acc = (total_chars - total_errors) / total_chars if total_chars else 0.0
    word_acc = correct_words / labeled if labeled else 0.0
    print("\n----- Accuracy Report -----")
    print(f"Total Characters: {total_chars}")
    print(f"Total Errors: {total_errors}")
    print(f"Character Accuracy: {char_acc:.2%}")
    print(f"Word Accuracy: {word_acc:.2%}")
    return char_acc, word_acc


def main():
    sys.stdout.reconfigure(errors="backslashreplace")
    parser = argparse.ArgumentParser(description="Distributed OCR master node")
    parser.add_argument("--config", default=os.path.join(BASE_DIR, "master_config.txt"))
    parser.add_argument("--min-workers", type=int, default=None,
                        help="wait for this many worker processes before dispatching (benchmarking)")
    parser.add_argument("--quiet", action="store_true", help="don't log every result")
    args = parser.parse_args()

    if not os.path.exists(args.config):
        raise SystemExit(f"Config file not found: {args.config}")
    config = load_config(args.config, {"port": "5000", "task_timeout": "120", "min_workers": "1"})
    image_dir = config.get("image_dir")
    if not image_dir:
        raise SystemExit(f"{args.config}: image_dir is required")
    if not os.path.isabs(image_dir):
        image_dir = os.path.join(BASE_DIR, image_dir)
    if not os.path.isdir(image_dir):
        raise SystemExit(f"{args.config}: image_dir does not exist: {image_dir}")
    port = int(config["port"])
    min_workers = args.min_workers if args.min_workers is not None else int(config["min_workers"])

    filenames = find_images(image_dir)
    board = TaskBoard(filenames, min_workers=max(1, min_workers))

    server = MasterServer(("0.0.0.0", port), WorkerHandler)
    server.board = board
    server.image_dir = image_dir
    server.task_timeout = float(config["task_timeout"])
    server.verbose = not args.quiet
    server.conn_lock = threading.Lock()   # guards the bookkeeping below
    server.connections = set()
    server.nodes = set()
    server.per_worker = collections.Counter()
    server.next_worker_id = 0

    print("----- Distributed OCR Pipeline: Master -----")
    print(f"Image directory: {image_dir}")
    print(f"Images queued: {len(filenames)}")
    print(f"Listening on port {port}")
    if min_workers > 1:
        print(f"Waiting for {min_workers} worker processes before dispatching")
    sys.stdout.flush()

    accept_thread = threading.Thread(target=server.serve_forever, name="Acceptor", daemon=True)
    accept_thread.start()

    try:
        board.all_done.wait()
    except KeyboardInterrupt:
        log("Interrupted; shutting down without writing results")
        server.shutdown()
        server.server_close()
        raise SystemExit(1)

    log("All images done. Sending SHUTDOWN to workers.")
    write_csv(board.results)

    # Let every connected worker collect its SHUTDOWN reply. Handlers waiting in
    # get_task() are woken by notify_all() in complete() and return None.
    deadline = time.time() + 15
    while time.time() < deadline:
        with server.conn_lock:
            if not server.connections:
                break
        time.sleep(0.1)
    with server.conn_lock:
        leftover = list(server.connections)
    for sock in leftover:  # unresponsive workers: close so their threads exit
        try:
            sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
    server.shutdown()
    server.server_close()

    total_ms = ((board.last_done - board.first_dispatch) * 1000) if board.first_dispatch else 0.0
    print("\n----- Pipeline Summary -----")
    print(f"Total Images Processed: {len(board.results)} / {len(filenames)}")
    print(f"Worker nodes seen: {len(server.nodes)} ({', '.join(sorted(server.nodes))})")
    print(f"Worker processes seen: {server.next_worker_id}")
    print(f"Images reassigned after failures: {board.reassigned}")
    print(f"Duplicate results rejected: {board.duplicates_rejected}")
    print(f"Total Processing Time (first dispatch to last result): {total_ms:.2f} ms")
    print("Images per worker process:")
    for worker_id, count in sorted(server.per_worker.items()):
        print(f"  {worker_id}: {count}")

    labels = load_labels(image_dir)
    char_acc = word_acc = None
    if labels:
        char_acc, word_acc = accuracy_report(board.results, labels)

    with open(SUMMARY_FILE, "w", encoding="utf-8") as f:
        json.dump({
            "images": len(board.results),
            "nodes": sorted(server.nodes),
            "worker_processes": server.next_worker_id,
            "total_ms": total_ms,
            "reassigned": board.reassigned,
            "duplicates_rejected": board.duplicates_rejected,
            "char_accuracy": char_acc,
            "word_accuracy": word_acc,
        }, f, indent=2)


if __name__ == "__main__":
    main()
