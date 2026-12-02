"""Bind-check private control ports without touching their current owners."""
import errno
from pathlib import Path
import socket
import time


def ephemeral_range():
    return tuple(map(int, Path('/proc/sys/net/ipv4/ip_local_port_range').read_text().split()))


def wait_for_ports(ports, status, hold, poll=5.):
    low, high = ephemeral_range()
    if len(set(ports)) != len(ports) or not all(1024 < port < low for port in ports):
        raise RuntimeError('Control ports must be unique and below the ephemeral range')
    started = time.monotonic()
    waits = 0
    while True:
        sockets = []
        try:
            for port in ports:
                sock = socket.socket()
                sockets.append(sock)
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                sock.bind(('127.0.0.1', port))
            return {'gate': 'PASS', 'ports': list(ports), 'ephemeral_range': [low, high],
                    'outside_ephemeral_range': True, 'simultaneously_bindable': True,
                    'waits': waits, 'wait_seconds': time.monotonic() - started,
                    'foreign_processes_untouched': True}
        except OSError as error:
            if error.errno != errno.EADDRINUSE:
                raise
            waits += 1
            status('WAITING_CONTROL_PORTS', ports=ports, foreign_processes_untouched=True)
        finally:
            for sock in sockets:
                sock.close()
        if Path(hold).exists():
            raise RuntimeError('HOLD while waiting for control ports')
        time.sleep(poll)
