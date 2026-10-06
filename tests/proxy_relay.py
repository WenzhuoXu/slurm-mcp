"""A stand-in ``ProxyCommand`` for the transport tests: relay stdin/stdout to a TCP host:port.

Plays the part of ``gcloud compute start-iap-tunnel ... --listen-on-stdin`` (CMU Orchard) without the Cloud
SDK, including the one habit that matters: writing to **stderr** before and after the SSH handshake. The
flags make it misbehave on purpose:

  --stderr-before        one warning line on stderr before anything is relayed
  --stderr-after S       one warning line on stderr S seconds into the session (mid-stream)
  --fail-auth            exit 1 with gcloud's "Reauthentication required" message, nothing relayed
  --die MESSAGE          exit 3 with MESSAGE on stderr, nothing relayed
  --as NAME              ignored; lets a test put a word such as "gcloud" into the command line
"""
from __future__ import annotations

import argparse
import os
import socket
import sys
import threading
import time


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("host")
    ap.add_argument("port", type=int)
    ap.add_argument("--stderr-before", action="store_true")
    ap.add_argument("--stderr-after", type=float, default=None)
    ap.add_argument("--fail-auth", action="store_true")
    ap.add_argument("--die", default=None)
    ap.add_argument("--as", dest="as_", default=None)
    a = ap.parse_args()

    if a.fail_auth:
        sys.stderr.write("ERROR: (gcloud.compute.start-iap-tunnel) There was a problem refreshing your current "
                         "auth tokens: Reauthentication required.\nPlease run:\n\n  $ gcloud auth login\n\n"
                         "to obtain new access credentials.\n")
        sys.exit(1)
    if a.die is not None:
        sys.stderr.write(f"ERROR: {a.die}\n")
        sys.exit(3)
    try:
        import msvcrt
        msvcrt.setmode(sys.stdin.fileno(), os.O_BINARY)
        msvcrt.setmode(sys.stdout.fileno(), os.O_BINARY)
    except ImportError:
        pass
    if a.stderr_before:
        sys.stderr.write("WARNING: relay chatter before the handshake\n")
        sys.stderr.flush()
    sock = socket.create_connection((a.host, a.port))

    def up() -> None:
        while True:
            data = os.read(0, 65536)
            if not data:
                break
            sock.sendall(data)
        try:
            sock.shutdown(socket.SHUT_WR)
        except OSError:
            pass

    def late() -> None:
        time.sleep(a.stderr_after)
        sys.stderr.write("WARNING: relay chatter after the handshake\n")
        sys.stderr.flush()

    threading.Thread(target=up, daemon=True).start()
    if a.stderr_after is not None:
        threading.Thread(target=late, daemon=True).start()
    while True:
        data = sock.recv(65536)
        if not data:
            break
        os.write(1, data)
    os._exit(0)


if __name__ == "__main__":
    main()
