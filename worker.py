"""Worker node of the distributed OCR pipeline.

Starts n_workers processes. Each process opens its own TCP connection to the
master, then repeatedly asks for an image, preprocesses it, runs OCR, and
sends the text back, until the master replies SHUTDOWN. The worker node never
reads images from disk; it only gets them over the network.

Usage: python worker.py [--config worker_config.txt]
"""
import argparse
import multiprocessing as mp
import os
import signal
import socket
import sys
import time

from common.protocol import ConnectionClosed, enable_keepalive, load_config, recv_msg, send_msg

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CONNECT_RETRY_SECONDS = 60  # how long to keep retrying if the master isn't up yet


def log(print_lock, node, proc, message):
    with print_lock:
        print(f"[{node} p{proc}] {message}", flush=True)


def connect(host, port, print_lock, node, proc):
    """Connect to the master, retrying while it starts up."""
    deadline = time.time() + CONNECT_RETRY_SECONDS
    while True:
        try:
            sock = socket.create_connection((host, port), timeout=5)
            sock.settimeout(None)
            enable_keepalive(sock)
            return sock
        except OSError as error:
            if time.time() > deadline:
                log(print_lock, node, proc, f"Could not reach master at {host}:{port}: {error}")
                return None
            time.sleep(1)


def worker_process(host, port, node, proc, print_lock, stats_lock, processed, busy_ms):
    """One worker process. processed/busy_ms are node-wide counters shared by
    all processes on this node, so updates are done under stats_lock."""
    # Don't inherit the parent's stop handler; a signal simply ends this process
    signal.signal(signal.SIGTERM, signal.SIG_DFL)
    signal.signal(signal.SIGINT, signal.SIG_DFL)
    from common.ocr import decode_image, preprocess_image, run_ocr

    parent_pid = os.getppid()
    parent = mp.parent_process()

    def parent_died():
        # On Linux a child whose parent dies is re-parented, so its ppid
        # changes. Windows never re-parents, so also watch the parent's
        # process handle through multiprocessing.
        return os.getppid() != parent_pid or (parent is not None and not parent.is_alive())

    sock = connect(host, port, print_lock, node, proc)
    if sock is None:
        return
    with sock:
        try:
            send_msg(sock, {"type": "HELLO", "node": node, "proc": proc, "pid": os.getpid()})
            header, _ = recv_msg(sock)
            worker_id = header.get("worker_id", "?")
            log(print_lock, node, proc, f"Registered with master as {worker_id}")

            while True:
                # If worker.py itself was killed (e.g. SIGKILL, which it can't
                # catch to stop us), finish here instead of running orphaned.
                # Closing the socket lets the master see this process leave.
                if parent_died():
                    log(print_lock, node, proc, "Parent worker.py process died; disconnecting")
                    return
                send_msg(sock, {"type": "GET_TASK"})
                header, payload = recv_msg(sock)

                if header["type"] == "SHUTDOWN":
                    log(print_lock, node, proc, "Received SHUTDOWN")
                    return
                if header["type"] != "TASK":
                    raise ValueError(f"unexpected message {header['type']}")

                task_id, filename = header["task_id"], header["filename"]
                start = time.perf_counter()
                error = None
                # A bad image must not kill the process; report it instead
                try:
                    text = run_ocr(preprocess_image(decode_image(payload)))
                except Exception as exc:
                    text, error = "", f"{type(exc).__name__}: {exc}"
                    log(print_lock, node, proc, f"Could not process {filename}: {error}")
                elapsed_ms = (time.perf_counter() - start) * 1000

                send_msg(sock, {
                    "type": "RESULT", "task_id": task_id, "filename": filename,
                    "text": text, "processing_time_ms": elapsed_ms, "error": error,
                })
                ack, _ = recv_msg(sock)

                with stats_lock:
                    processed.value += 1
                    busy_ms.value += elapsed_ms
                log(print_lock, node, proc,
                    f"{filename} in {elapsed_ms:.0f} ms -> {text!r}"
                    + ("" if ack.get("accepted", True) else " (master already had it)"))
        except (ConnectionClosed, ConnectionError, OSError) as error:
            log(print_lock, node, proc, f"Lost connection to master: {error}")


def main():
    sys.stdout.reconfigure(errors="backslashreplace")
    parser = argparse.ArgumentParser(description="Distributed OCR worker node")
    parser.add_argument("--config", default=os.path.join(BASE_DIR, "worker_config.txt"))
    parser.add_argument("--n-workers", type=int, default=None,
                        help="override n_workers from the config file (e.g. between benchmark runs)")
    args = parser.parse_args()

    if not os.path.exists(args.config):
        raise SystemExit(f"Config file not found: {args.config}")
    config = load_config(args.config, {"master_port": "5000", "n_workers": "2"})
    host = config.get("master_host")
    if not host:
        raise SystemExit(f"{args.config}: master_host is required")
    port = int(config["master_port"])
    if args.n_workers is not None:
        if args.n_workers < 1:
            raise SystemExit("--n-workers must be at least 1")
        n_workers = args.n_workers
    else:
        n_workers = int(config["n_workers"])
        if n_workers < 1:
            raise SystemExit(f"{args.config}: n_workers must be at least 1")
    node = config.get("node_name") or socket.gethostname()

    from common.ocr import check_tesseract
    check_tesseract()

    print("----- Distributed OCR Pipeline: Worker Node -----")
    print(f"Node: {node}")
    print(f"Master: {host}:{port}")
    print(f"Worker processes: {n_workers}", flush=True)

    # Shared state within this node, protected by locks
    print_lock = mp.Lock()
    stats_lock = mp.Lock()
    processed = mp.Value("i", 0, lock=False)   # guarded by stats_lock
    busy_ms = mp.Value("d", 0.0, lock=False)   # guarded by stats_lock

    procs = [
        mp.Process(target=worker_process, name=f"OCR-Worker-{i}",
                   args=(host, port, node, i, print_lock, stats_lock, processed, busy_ms))
        for i in range(1, n_workers + 1)
    ]

    # If this node is stopped (Ctrl+C or kill), stop the worker
    # processes too. Their connections drop and the master reassigns their images.
    def stop(signum, frame):
        for p in procs:
            if p.is_alive():
                p.terminate()
        raise SystemExit(1)
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)

    start = time.perf_counter()
    for p in procs:
        p.start()
    for p in procs:
        p.join()
    wall_ms = (time.perf_counter() - start) * 1000

    with stats_lock:
        print("\n----- Worker Node Summary -----")
        print(f"Node: {node}")
        print(f"Images processed on this node: {processed.value}")
        print(f"Total OCR time across processes: {busy_ms.value:.0f} ms")
        print(f"Node wall time: {wall_ms:.0f} ms", flush=True)


if __name__ == "__main__":
    main()
