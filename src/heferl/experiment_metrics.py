"""Payload I/O counters and process lifetime peak RSS (not WAN/RPC traffic)."""
from contextlib import contextmanager
import io
import os
import resource
import socket
import sys


def process_info():
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return dict(hostname=socket.gethostname(), pid=os.getpid(), peak_rss_bytes=int(rss * (1 if sys.platform == 'darwin' else 1024)))


class MeasuredFilesystem:
    def __init__(self, fs):
        self.fs = fs
        self.measurements = dict(upload_bytes=0, download_bytes=0, uploads=0, downloads=0)

    def __getattr__(self, name):
        return getattr(self.fs, name)

    def put(self, source, key):
        self.fs.put(source, key)
        self.measurements['upload_bytes'] += os.path.getsize(source)
        self.measurements['uploads'] += 1

    def get(self, key, target):
        self.fs.get(key, target)
        self.measurements['download_bytes'] += os.path.getsize(target)
        self.measurements['downloads'] += 1

    @contextmanager
    def open(self, key, mode='r'):
        with self.fs.open(key, mode) as handle:
            yield handle
            try:
                size = handle.tell()
            except (OSError, io.UnsupportedOperation):
                size = None
        if size is None:
            size = self.fs.info(key)['size']
        direction = 'upload' if any(c in mode for c in 'wax+') else 'download'
        self.measurements[direction + '_bytes'] += size
        self.measurements[direction + 's'] += 1


def storage_measurements(fs):
    return dict(fs.measurements) if isinstance(fs, MeasuredFilesystem) else {}
