#!/usr/bin/env python3
"""Static HTTP server with full RFC-7233 `Range` (`206 Partial Content`) support for instant `<audio>` scrubbing."""
from __future__ import annotations

import argparse
import os
import re
from functools import partial
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

RANGE_RE = re.compile(r"bytes=(\d*)-(\d*)")


class RangeHTTPRequestHandler(SimpleHTTPRequestHandler):
    """Serves static files with `Accept-Ranges: bytes` and `206 Partial Content` so browser audio scrubbing works."""

    def send_head(self):
        path = self.translate_path(self.path)
        if os.path.isdir(path):
            return super().send_head()
        ctype = self.guess_type(path)
        try:
            f = open(path, "rb")
        except OSError:
            self.send_error(HTTPStatus.NOT_FOUND, "File not found")
            return None

        try:
            fs = os.fstat(f.fileno())
            size = fs.st_size
            range_hdr = self.headers.get("Range")
            if range_hdr:
                m = RANGE_RE.match(range_hdr.strip())
                if m:
                    s_start, s_end = m.group(1), m.group(2)
                    if s_start == "" and s_end != "":
                        # Suffix range: last N bytes
                        n_suf = int(s_end)
                        start = max(0, size - n_suf)
                        end = size - 1
                    else:
                        start = int(s_start) if s_start else 0
                        end = int(s_end) if s_end else (size - 1)
                    if start >= size or start > end:
                        f.close()
                        self.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                        self.send_header("Content-Range", f"bytes */{size}")
                        self.end_headers()
                        return None
                    end = min(end, size - 1)
                    length = end - start + 1
                    self._range_bounds = (start, end)
                    self.send_response(HTTPStatus.PARTIAL_CONTENT)
                    self.send_header("Content-type", ctype)
                    self.send_header("Accept-Ranges", "bytes")
                    self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
                    self.send_header("Content-Length", str(length))
                    self.send_header("Last-Modified", self.date_time_string(fs.st_mtime))
                    self.send_header("Cache-Control", "no-cache")
                    self.end_headers()
                    f.seek(start)
                    return f

            self._range_bounds = None
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-type", ctype)
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(size))
            self.send_header("Last-Modified", self.date_time_string(fs.st_mtime))
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            return f
        except Exception:
            f.close()
            raise

    def copyfile(self, source, outputfile):
        bounds = getattr(self, "_range_bounds", None)
        if bounds is None:
            return super().copyfile(source, outputfile)
        start, end = bounds
        remaining = end - start + 1
        bufsize = 64 * 1024
        while remaining > 0:
            chunk = source.read(min(bufsize, remaining))
            if not chunk:
                break
            outputfile.write(chunk)
            remaining -= len(chunk)

    def log_message(self, format, *args):
        # Quiet clean logging
        pass


def main() -> None:
    ap = argparse.ArgumentParser(description="HTTP Range-capable server for instant audio scrubbing")
    ap.add_argument("--bind", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8770)
    ap.add_argument("--directory", required=True)
    args = ap.parse_args()
    handler = partial(RangeHTTPRequestHandler, directory=args.directory)
    httpd = ThreadingHTTPServer((args.bind, args.port), handler)
    print(f"[RangeHTTP] Serving {args.directory} at http://{args.bind}:{args.port}/ (206 Partial Content enabled)", flush=True)
    httpd.serve_forever()


if __name__ == "__main__":
    main()
