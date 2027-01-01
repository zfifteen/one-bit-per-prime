"""A complete local PNN/1 sender and receiver through connected sockets."""
import socket
from concurrent.futures import ThreadPoolExecutor

from pnn import Catalog, query, FULL, SUM


def main():
    rows = [(0x3f800000, 0), (0, 0x3f800000), (0x3f000000, 0x3f000000)]
    catalog = Catalog(rows)
    client, server = socket.socketpair()
    with client, server, ThreadPoolExecutor(max_workers=1) as pool:
        client.settimeout(5)
        server.settimeout(5)
        for mode, depth in [(FULL, 32), (SUM, 14), (SUM, 3)]:
            job = pool.submit(catalog.serve_one, server)
            result = query(client, rows[2], mode, depth)
            if job.result() != result.index or result.index != 2:
                raise RuntimeError("incorrect reply")
            print(f"depth={depth:2} row={result.index} refined={result.refined} "
                  f"application bytes={result.sent + result.received}")


if __name__ == "__main__":
    main()
