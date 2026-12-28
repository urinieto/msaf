"""Server of the page that anybody can use, with limits.

It has to be behind a proxy that uses HTTPS, like the ones of the hosting services.

The audio of the songs that the visitors add is deleted when the page has finished
analyzing them, and only what was computed is kept. If it's needed again, the page
sends it again.
"""
import os
import re
import secrets
import threading
import time
from collections import Counter
from contextlib import contextmanager
from copy import copy
from http import HTTPStatus
from http.cookies import CookieError, SimpleCookie
from urllib.parse import urlsplit

import soundfile

from msaf.exceptions import DownbeatEstimatorNotFound

from .server import Handler, RequestError, Server
from .session import Session

MAX_MEGABYTES = 30
MAX_MINUTES = 10
# Of all the channels, so that they fit in memory: 10 minutes in stereo at 48 kHz
MAX_SAMPLES = MAX_MINUTES * 60 * 2 * 48000
MAX_SONGS = 5  # Of each visitor
MAX_TOTAL_SONGS = 20
MAX_VISITORS = 200
MAX_WAITING = 10
MAX_WAITING_VISITOR = 3
IDLE_MINUTES = 30
IDLE_AUDIO_MINUTES = 5  # If the page couldn't say that it had finished
WAIT_SECONDS = 180
COOKIE = "msaf"
DELETED = "This song was deleted after analyzing it. Add it again"


class VisitorSession(Session):
    """Songs of a visitor, after the ones that everybody can open."""

    def __init__(self, shared):
        super().__init__()
        for song in shared.songs:
            # The features are shared, but not the results
            song = copy(song)
            song.results = []
            self.songs.append(song)
        self.last_use = time.monotonic()
        self.requests = 0  # Being answered now
        self.waiting = 0  # Of those, the ones that compute something
        self.uploads = 0
        self.n_shared = len(self.songs)

    def close(self):
        super().close()
        for song in self.songs[self.n_shared :]:
            song.file_struct.clear_memory()


class Visitors:
    """Sessions of all the visitors, which are deleted when they aren't used."""

    def __init__(self, shared):
        self.shared = shared
        self.sessions = {}
        self.waiting = 0
        self.turn = threading.Lock()  # One computation at a time
        self.last_song = None  # The only one that visitors added with its audio
        self._uses = Counter()  # Computations of each song, also the waiting ones
        self._finished = set()  # Songs to delete when their computations end
        self._lock = threading.Lock()

    def enter(self, token, create=False):
        """Session of a visitor (or None) and its token. Call `leave` later."""
        self.clean()
        with self._lock:
            session = self.sessions.get(token)
            if session is None and create:
                if len(self.sessions) >= MAX_VISITORS:
                    self._delete_oldest()
                token = secrets.token_urlsafe(24)
                session = self.sessions[token] = VisitorSession(self.shared)
            if session is not None:
                session.requests += 1
                session.last_use = time.monotonic()
            return session, token

    def leave(self, session):
        with self._lock:
            session.requests -= 1
            session.last_use = time.monotonic()

    def clean(self):
        """Deletes the sessions that haven't been used for a while."""
        limit = time.monotonic() - 60 * IDLE_MINUTES
        audio_limit = time.monotonic() - 60 * IDLE_AUDIO_MINUTES
        with self._lock:
            for token, session in list(self.sessions.items()):
                if session.requests:
                    continue
                if session.last_use < limit:
                    self.sessions.pop(token).close()
                elif session.last_use < audio_limit:
                    for song in session.songs[session.n_shared :]:
                        self._delete_audio(song)

    def _delete_audio(self, song):
        """Deletes the file of a song, and its audio in memory."""
        self._finished.discard(song)
        song.file_struct.clear_audio()
        try:
            os.remove(song.path)
        except FileNotFoundError:
            pass

    def finish_song(self, session, song):
        """Deletes the audio of a song that a visitor added, as soon as nothing
        is being computed with it."""
        if song in session.songs[: session.n_shared]:
            return
        with self._lock:
            if self._uses[song]:
                self._finished.add(song)
            else:
                self._delete_audio(song)

    def restore_song(self, song, path):
        """Puts the file of a song back."""
        with self._lock:
            self._finished.discard(song)
            os.replace(path, song.path)

    def _delete_oldest(self, with_songs=False):
        idle = [
            (session.last_use, token)
            for token, session in self.sessions.items()
            if not session.requests and (session.uploads or not with_songs)
        ]
        if not idle:
            raise RequestError(
                HTTPStatus.SERVICE_UNAVAILABLE,
                "There are too many visitors now. Try again in a few minutes",
            )
        self.sessions.pop(min(idle)[1]).close()

    def reserve_song(self, session):
        """Counts a new song, and makes space for it."""
        with self._lock:
            if session.uploads >= MAX_SONGS:
                raise RequestError(
                    HTTPStatus.TOO_MANY_REQUESTS,
                    f"You can't add more than {MAX_SONGS} songs. They're deleted "
                    f"after {IDLE_MINUTES} minutes without using the page",
                )
            if sum(s.uploads for s in self.sessions.values()) >= MAX_TOTAL_SONGS:
                self._delete_oldest(with_songs=True)
            session.uploads += 1

    def release_song(self, session):
        with self._lock:
            session.uploads -= 1

    @contextmanager
    def take_turn(self, session, song):
        """Waits until nothing else is being computed with any song."""
        busy = RequestError(
            HTTPStatus.SERVICE_UNAVAILABLE,
            "MSAF is busy with other songs. Try again in a minute",
        )
        with self._lock:
            if self.waiting >= MAX_WAITING or session.waiting >= MAX_WAITING_VISITOR:
                raise busy
            self.waiting += 1
            session.waiting += 1
            self._uses[song] += 1
        try:
            if not self.turn.acquire(timeout=WAIT_SECONDS):
                raise busy
            try:
                self._forget_last_song(session, song)
                yield
            except RequestError:
                raise
            except Exception as error:
                if os.path.isfile(song.path):
                    raise
                raise RequestError(HTTPStatus.CONFLICT, DELETED) from error
            finally:
                self.turn.release()
        finally:
            with self._lock:
                self.waiting -= 1
                session.waiting -= 1
                self._uses[song] -= 1
                if not self._uses[song]:
                    del self._uses[song]
                    if song in self._finished:
                        self._delete_audio(song)

    def _forget_last_song(self, session, song):
        """The audio of all the songs wouldn't fit in memory."""
        if song in session.songs[: session.n_shared] or song is self.last_song:
            return
        if self.last_song is not None:
            self.last_song.file_struct.clear_audio()
        self.last_song = song


class PublicHandler(Handler):
    """Answers the requests of the pages of all the visitors."""

    timeout = 60  # Seconds without receiving or sending anything
    max_upload = MAX_MEGABYTES * 10**6
    _new_token = None
    _song = None  # The one of the request
    _accepted = False  # Whether the song that was received is fine

    def _answer(self, method):
        self.session = self._new_token = None
        try:
            super()._answer(method)
        finally:
            if self.session is not None:
                self.server.visitors.leave(self.session)

    def _check_origin(self):
        origin = self.headers.get("Origin")
        if origin is not None and urlsplit(origin).netloc != self.headers.get("Host"):
            raise RequestError(HTTPStatus.FORBIDDEN, "Only the page can use the server")

    def _find_session(self, url):
        if not url.path.startswith("/api/"):
            return None
        try:
            cookie = SimpleCookie(self.headers.get("Cookie") or "").get(COOKIE)
        except CookieError:
            cookie = None
        token = cookie.value if cookie else None
        # They start when the page is opened
        create = url.path == "/api/info"
        session, new_token = self.server.visitors.enter(token, create)
        if session is None:
            if self.command == "GET" and self._is_shared_audio(url):
                return None  # To keep listening to the songs that aren't private
            raise RequestError(
                HTTPStatus.GONE,
                "Your songs were deleted, since the page wasn't used for a while. "
                "Reload it to start again",
            )
        if new_token != token:
            self._new_token = new_token
        return session

    def _is_shared_audio(self, url):
        match = re.fullmatch(r"/api/songs/(\d+)/audio", url.path)
        return bool(match) and int(match[1]) < len(self.server.visitors.shared.songs)

    def end_headers(self):
        if self._new_token:
            secure = self.headers.get("X-Forwarded-Proto") == "https"
            self.send_header(
                "Set-Cookie",
                f"{COOKIE}={self._new_token}; Path=/; HttpOnly; SameSite=Lax"
                + ("; Secure" if secure else ""),
            )
        super().end_headers()

    def _describe_error(self, error):
        """The details are only in the log, since they can have paths."""
        if isinstance(error, DownbeatEstimatorNotFound):
            return "The bars aren't available here. Choose one frame per beat"
        return "MSAF couldn't do it. Try with other options, or with another song"

    def _get_song(self, match):
        if self.session is None:
            return self.server.visitors.shared.songs[int(match[1])]
        self._song = super()._get_song(match)
        return self._song

    def _take_turn(self):
        return self.server.visitors.take_turn(self.session, self._song)

    def _get_info(self):
        limits = dict(megabytes=MAX_MEGABYTES, minutes=MAX_MINUTES, idle=IDLE_MINUTES)
        return dict(super()._get_info(), limits=limits, about=self.server.about)

    def _send_audio(self, path):
        if not os.path.isfile(path):
            raise RequestError(HTTPStatus.CONFLICT, DELETED)
        super()._send_audio(path)

    def _restore_song(self, song):
        """Receives again a song that was deleted."""
        if song in self.session.songs[: self.session.n_shared]:
            raise RequestError(HTTPStatus.BAD_REQUEST, "Wrong request")
        length = int(self.headers.get("Content-Length") or 0)
        if not 0 < length <= self.max_upload:
            raise RequestError(HTTPStatus.BAD_REQUEST, "The file is too large")
        path = self.session.upload_path(os.path.basename(song.path))
        try:
            self._receive(path, length)
            self._check_song(path)
            self.server.visitors.restore_song(song, path)
        finally:
            self.session.delete_upload(path)
        self._send_json({})

    def _post(self, url):
        match = re.fullmatch(r"/api/songs/(\d+)/(audio|finish)", url.path)
        if match:
            song = self._get_song(match)
            if match[2] == "audio":
                return self._restore_song(song)
            self.server.visitors.finish_song(self.session, song)
            return self._send_json({})
        if url.path != "/api/songs":
            return super()._post(url)
        self.server.visitors.reserve_song(self.session)
        self._accepted = False
        try:
            super()._post(url)
        finally:
            if not self._accepted:
                self.server.visitors.release_song(self.session)

    def _check_song(self, path):
        """Only reads the header, since a small file can be a very long song."""
        try:
            info = soundfile.info(path)
        except soundfile.LibsndfileError as error:
            raise RequestError(
                HTTPStatus.BAD_REQUEST,
                "This file can't be opened. Try with MP3, WAV, FLAC, or OGG",
            ) from error
        if (
            info.duration > 60 * MAX_MINUTES
            or info.frames * info.channels > MAX_SAMPLES
        ):
            raise RequestError(
                HTTPStatus.BAD_REQUEST,
                f"The song is too long: it can have up to {MAX_MINUTES} minutes",
            )
        self._accepted = True


class PublicServer(Server):
    """Server for other computers, with a session for each visitor."""

    def __init__(self, session, port=0, host="0.0.0.0", about=None):
        super().__init__(session, port, host, PublicHandler)
        self.about = about
        self.visitors = Visitors(session)
        self._next_clean = 0

    def service_actions(self):
        """Called every half a second."""
        if time.monotonic() > self._next_clean:
            self._next_clean = time.monotonic() + 60
            self.visitors.clean()

    def server_close(self):
        super().server_close()
        for session in self.visitors.sessions.values():
            session.close()
