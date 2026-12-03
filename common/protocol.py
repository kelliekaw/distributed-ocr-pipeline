"""Message framing shared by the master and the workers.

Every message on the wire is:

    [4-byte header length][JSON header][payload bytes]

The header is a small JSON object with a "type" field. If the message carries
binary data (an image), the header has a "payload_len" field and exactly that
many raw bytes follow. JSON is used instead of pickle because unpickling data
received from a socket can run arbitrary code.

Message types
  worker -> master   HELLO       {node, pid}                       register a worker process
                     GET_TASK    {}                                ask for the next image
                     RESULT      {task_id, filename, text, processing_time_ms}
  master -> worker   WELCOME     {worker_id}
                     TASK        {task_id, filename, payload_len} + image bytes
                     SHUTDOWN    {}                                all images are done
                     ACK         {accepted}                        reply to RESULT
"""
import json
import socket
import struct

HEADER_SIZE = struct.Struct("!I")  # network byte order, unsigned 32-bit
MAX_HEADER = 64 * 1024
MAX_PAYLOAD = 64 * 1024 * 1024


class ConnectionClosed(Exception):
    """The other side closed the connection."""


def _recv_exact(sock, n):
    # recv() may return fewer bytes than asked for, so keep reading until we
    # have all n bytes or the peer closes the connection.
    chunks = []
    remaining = n
    while remaining:
        chunk = sock.recv(min(remaining, 1 << 16))
        if not chunk:
            raise ConnectionClosed("connection closed by peer")
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def send_msg(sock, header, payload=b""):
    header = dict(header)
    if payload:
        header["payload_len"] = len(payload)
    data = json.dumps(header).encode("utf-8")
    # sendall() is one call, so the whole frame goes out together. Each socket
    # is only ever used by one thread, so frames can't interleave.
    sock.sendall(HEADER_SIZE.pack(len(data)) + data + payload)


def recv_msg(sock):
    (header_len,) = HEADER_SIZE.unpack(_recv_exact(sock, HEADER_SIZE.size))
    if header_len > MAX_HEADER:
        raise ValueError(f"header too large: {header_len} bytes")
    header = json.loads(_recv_exact(sock, header_len).decode("utf-8"))
    payload_len = int(header.get("payload_len", 0))
    if payload_len > MAX_PAYLOAD:
        raise ValueError(f"payload too large: {payload_len} bytes")
    payload = _recv_exact(sock, payload_len) if payload_len else b""
    return header, payload


def enable_keepalive(sock):
    """Let the OS notice a peer that vanished without closing the connection
    (e.g. a pulled network cable), instead of waiting forever."""
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
    for name, value in (("TCP_KEEPIDLE", 10), ("TCP_KEEPINTVL", 5), ("TCP_KEEPCNT", 3)):
        if hasattr(socket, name):  # Linux; not all options exist on Windows/macOS
            sock.setsockopt(socket.IPPROTO_TCP, getattr(socket, name), value)


def load_config(path, defaults=None):
    """Parse a key=value config file. Blank lines and # comments are ignored."""
    config = dict(defaults or {})
    with open(path, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if "=" not in line:
                raise SystemExit(f"{path}:{line_no}: expected key=value, got {line!r}")
            key, value = line.split("=", 1)
            config[key.strip()] = value.strip()
    return config
