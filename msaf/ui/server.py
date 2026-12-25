"""Server of the page, which only accepts connections from this computer."""
import json
import logging
import math
import os
import re
import shutil
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, quote, unquote, urlsplit

from .session import Session

STATIC_DIR = os.path.join(os.path.dirname(__file__), "static")
STATIC_FILES = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/ui.css": ("ui.css", "text/css; charset=utf-8"),
    "/ui.js": ("ui.js", "text/javascript; charset=utf-8"),
}
AUDIO_TYPES = {
    ".wav": "audio/wav",
    ".mp3": "audio/mpeg",
    ".flac": "audio/flac",
    ".ogg": "audio/ogg",
    ".m4a": "audio/mp4",
    ".aif": "audio/aiff",
    ".aiff": "audio/aiff",
}
MAX_UPLOAD = 1 << 30
MAX_JSON = 1 << 16


class RequestError(Exception):
    """A request that can't be answered."""

    def __init__(self, status, message):
        super().__init__(message)
        self.status = status


def _without_nans(value):
    """NaNs aren't valid in JSON."""
    if isinstance(value, dict):
        return {key: _without_nans(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_without_nans(item) for item in value]
    return None if isinstance(value, float) and not math.isfinite(value) else value


class Handler(BaseHTTPRequestHandler):
    """Answers the requests of the page."""

    protocol_version = "HTTP/1.1"
    server_version = "MSAF"

    def log_message(self, format, *args):
        logging.debug(format, *args)

    def do_GET(self):
        self._answer(self._get)

    def do_POST(self):
        self._answer(self._post)

    def _answer(self, method):
        """Answers with JSON when there's an error."""
        try:
            self._check_origin()
            method(urlsplit(self.path))
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True  # The page stopped waiting
        except RequestError as error:
            self._send_error(error.status, str(error))
        except Exception as error:
            logging.exception("Error in %s", self.path)
            message = str(error) or type(error).__name__
            self._send_error(HTTPStatus.INTERNAL_SERVER_ERROR, message)

    def _check_origin(self):
        """Other web pages that are open in the browser can't use the server."""
        port = self.server.server_address[1]
        hosts = (f"127.0.0.1:{port}", f"localhost:{port}")
        origin = self.headers.get("Origin")
        if self.headers.get("Host") not in hosts or (
            origin is not None and origin not in [f"http://{host}" for host in hosts]
        ):
            raise RequestError(HTTPStatus.FORBIDDEN, "Only the page can use the server")

    def _send(self, content, content_type, status=HTTPStatus.OK, headers=()):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(content)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy", "default-src 'self'; img-src data:")
        for name, value in headers:
            self.send_header(name, value)
        self.end_headers()
        self.wfile.write(content)

    def _send_json(self, value, status=HTTPStatus.OK, headers=()):
        content = json.dumps(_without_nans(value)).encode()
        self._send(content, "application/json", status, headers)

    def _send_error(self, status, message):
        # What the page was sending may not have been read
        self.close_connection = True
        self._send_json({"error": message}, status, [("Connection", "close")])

    def _get_song(self, match):
        songs = self.server.session.songs
        if int(match[1]) >= len(songs):
            raise RequestError(HTTPStatus.NOT_FOUND, "The song isn't open")
        return songs[int(match[1])]

    def _get(self, url):
        session = self.server.session
        if url.path in STATIC_FILES:
            name, content_type = STATIC_FILES[url.path]
            with open(os.path.join(STATIC_DIR, name), "rb") as f:
                return self._send(f.read(), content_type)
        if url.path == "/api/info":
            return self._send_json(session.get_info())
        match = re.fullmatch(r"/api/songs/(\d+)/(\w+)(?:/(\d+))?", url.path)
        if not match:
            raise RequestError(HTTPStatus.NOT_FOUND, "Not found")
        song, action = self._get_song(match), match[2]
        if action == "audio":
            return self._send_audio(song.path)
        if action == "jams" and match[3] and int(match[3]) < len(song.results):
            name = quote(song.name + ".jams")
            headers = [("Content-Disposition", f"attachment; filename*=UTF-8''{name}")]
            content = song.export_jams(int(match[3]))
            return self._send(content, "application/json", headers=headers)
        with session.lock:
            if action == "analysis":
                result = song.analyze()
            elif action == "beats":
                result = song.get_beats()
            elif action == "similarity":
                feature = parse_qs(url.query).get("feature", ["pcp"])[0]
                self._check_option("features", feature)
                matrix = song.compute_similarity(feature)
                return self._send(matrix.tobytes(), "application/octet-stream")
            else:
                raise RequestError(HTTPStatus.NOT_FOUND, "Not found")
        self._send_json(result)

    def _check_option(self, kind, value):
        if value not in self.server.session.get_info()[kind]:
            raise RequestError(HTTPStatus.BAD_REQUEST, f"Unknown {kind}: {value}")

    def _post(self, url):
        session = self.server.session
        length = int(self.headers.get("Content-Length") or 0)
        if url.path == "/api/songs":
            if not 0 < length <= MAX_UPLOAD:
                raise RequestError(HTTPStatus.BAD_REQUEST, "The file is too large")
            try:
                path = session.upload_path(unquote(self.headers.get("X-Name") or ""))
            except ValueError as error:
                raise RequestError(HTTPStatus.BAD_REQUEST, str(error)) from error
            self._receive(path, length)
            song = session.add_song(path)
            return self._send_json({"id": song, "name": session.songs[song].name})
        match = re.fullmatch(r"/api/songs/(\d+)/segment", url.path)
        if not match:
            raise RequestError(HTTPStatus.NOT_FOUND, "Not found")
        song = self._get_song(match)
        if not 0 < length <= MAX_JSON:
            raise RequestError(HTTPStatus.BAD_REQUEST, "Wrong request")
        try:
            params = json.loads(self.rfile.read(length))
            boundaries, labels = params["boundaries_id"], params["labels_id"]
            feature, barwise = params["feature"], params["barwise"]
        except (ValueError, KeyError, TypeError) as error:
            raise RequestError(HTTPStatus.BAD_REQUEST, "Wrong request") from error
        self._check_option("boundaries", boundaries)
        if labels is not None:
            self._check_option("labels", labels)
        self._check_option("features", feature)
        with session.lock:
            result = song.segment(boundaries, labels, feature, barwise)
        self._send_json(result)

    def _receive(self, path, length):
        """Saves the file that the page is sending."""
        with open(path, "wb") as f:
            while length > 0:
                block = self.rfile.read(min(length, 1 << 16))
                if not block:
                    raise ConnectionResetError
                f.write(block)
                length -= len(block)

    def _send_audio(self, path):
        """Sends a song, or the part of it that the browser asks for."""
        extension = os.path.splitext(path)[1].lower()
        size = os.path.getsize(path)
        start, end = 0, size - 1
        match = re.fullmatch(r"bytes=(\d*)-(\d*)", self.headers.get("Range") or "")
        partial = match is not None and match.group(0) != "bytes=-"
        if partial:
            if match[1]:
                start = int(match[1])
                end = min(end, int(match[2])) if match[2] else end
            else:
                start = max(0, size - int(match[2]))
            if start > end:
                raise RequestError(
                    HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE, "Wrong range"
                )
        self.send_response(HTTPStatus.PARTIAL_CONTENT if partial else HTTPStatus.OK)
        self.send_header("Content-Type", AUDIO_TYPES.get(extension, "audio/basic"))
        self.send_header("Content-Length", str(end - start + 1))
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Cache-Control", "no-store")
        if partial:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.end_headers()
        with open(path, "rb") as f:
            f.seek(start)
            if end == size - 1:
                shutil.copyfileobj(f, self.wfile)
            else:
                self.wfile.write(f.read(end - start + 1))


class Server(ThreadingHTTPServer):
    """Server only for this computer. Port 0 is a free one."""

    daemon_threads = True

    def __init__(self, session, port=0):
        super().__init__(("127.0.0.1", port), Handler)
        self.session = session

    def handle_error(self, request, client_address):
        """The browser closes connections at any time: it isn't an error."""
        logging.debug("Connection closed", exc_info=True)


def run(paths=(), port=0, open_browser=True, cache_dir=None):
    """Opens the page, and waits until it's stopped with Ctrl+C.

    Parameters
    ----------
    paths: list of str
        Audio files, or folders with them.
    port: int
        Port of the server. 0 is a free one.
    open_browser: bool
        Whether to open the page in the browser.
    cache_dir: str
        Directory where the features are saved (see `msaf.process`).
    """
    session = Session(paths, cache_dir)
    try:
        with Server(session, port) as server:
            address = f"http://127.0.0.1:{server.server_address[1]}"
            print(f"MSAF is running at {address} (press Ctrl+C to stop it)", flush=True)
            if open_browser:
                webbrowser.open(address)
            try:
                server.serve_forever()
            except KeyboardInterrupt:
                print("\nStopped")
    finally:
        session.close()
