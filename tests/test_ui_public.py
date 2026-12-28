"""Tests of the web page for other computers (msaf ui --public)."""
import io
import json
import os
import threading
import time

import numpy as np
import pytest
import soundfile
from test_ui import SONG, Client

from msaf import cli
from msaf.exceptions import DownbeatEstimatorNotFound
from msaf.ui import public
from msaf.ui import server as ui_server
from msaf.ui.server import RequestError
from msaf.ui.session import Session


class Visitor(Client):
    """Keeps the cookie, as a browser."""

    def __init__(self, server, open_page=True):
        super().__init__(server)
        self.cookie = None
        if open_page:
            status, headers, content = self.get("/api/info")
            assert status == 200
            self.cookie = headers["Set-Cookie"].split(";")[0]
            self.info = json.loads(content)

    def send(self, method, path, body=None, headers=None):
        headers = dict(headers or {})
        if self.cookie:
            headers["Cookie"] = self.cookie
        return super().send(method, path, body, headers)

    def songs(self):
        return json.loads(self.get("/api/info")[2])["songs"]

    def add(self, content, name="mine.wav"):
        status, _, content = self.send("POST", "/api/songs", content, {"X-Name": name})
        return status, json.loads(content)


def make_song(seconds=2, sr=22050, **kwargs):
    song = io.BytesIO()
    noise = np.random.RandomState(0).uniform(-0.1, 0.1, int(seconds * sr))
    soundfile.write(song, noise, sr, format="WAV", **kwargs)
    return song.getvalue()


@pytest.fixture
def server():
    shared = Session([SONG])
    with public.PublicServer(shared, host="127.0.0.1") as server:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        yield server
        server.shutdown()
    shared.close()


def expire(server):
    for session in server.visitors.sessions.values():
        session.last_use -= 60 * public.IDLE_MINUTES + 1


def test_private_songs(server):
    one, two = Visitor(server), Visitor(server)
    assert one.cookie != two.cookie
    assert one.info["limits"] == {"megabytes": 30, "minutes": 10, "idle": 30}
    status, song = one.add(make_song())
    assert status == 200
    assert one.songs() == ["Mindless_cut", "mine"]
    assert one.get(f"/api/songs/{song['id']}/audio")[0] == 200
    # The other one can't see it or open it
    assert two.songs() == ["Mindless_cut"]
    for action in ("audio", "analysis", "beats"):
        assert two.get(f"/api/songs/{song['id']}/{action}")[0] == 404


def test_private_results(server):
    one, two = Visitor(server), Visitor(server)
    assert one.segment()[0] == 200
    assert one.get("/api/songs/0/jams/0")[0] == 200
    assert two.get("/api/songs/0/jams/0")[0] == 404
    assert server.session.songs[0].results == []
    # But the features are only computed once
    songs = [s.songs[0] for s in server.visitors.sessions.values()]
    assert songs[0].file_struct is songs[1].file_struct


def test_cookies(server):
    status, headers, _ = Visitor(server, False).get(
        "/api/info", {"X-Forwarded-Proto": "https"}
    )
    assert status == 200
    for flag in ("HttpOnly", "SameSite=Lax", "Secure"):
        assert flag in headers["Set-Cookie"]
    # The page doesn't need a session, but the rest does
    stranger = Visitor(server, False)
    status, headers, _ = stranger.get("/")
    assert status == 200 and "Set-Cookie" not in headers
    for stranger.cookie in (None, "msaf=made-up", "msaf=\x01;;="):
        assert stranger.get("/api/songs/0/analysis")[0] == 410
        # Except for the audio of the shared songs, to keep playing them
        assert stranger.get("/api/songs/0/audio")[0] == 200
        assert stranger.get("/api/songs/1/audio")[0] == 410
        assert stranger.send("POST", "/api/songs/0/audio", b"x")[0] == 410
    # The token isn't the one that was made up
    stranger.cookie = "msaf=made-up"
    assert "made-up" not in stranger.get("/api/info")[1]["Set-Cookie"]


def test_wrong_cookie(server, monkeypatch):
    def fail(value):
        raise public.CookieError

    monkeypatch.setattr(public, "SimpleCookie", fail)
    assert Visitor(server, False).get("/api/songs/0/analysis")[0] == 410


def test_origin(server):
    visitor = Visitor(server)
    host = {"Host": "msaf.example.com"}
    assert (
        visitor.get("/api/info", {**host, "Origin": "https://msaf.example.com"})[0]
        == 200
    )
    assert (
        visitor.get("/api/info", {**host, "Origin": "https://evil.example"})[0] == 403
    )


def test_idle_visitors(server):
    visitor = Visitor(server)
    visitor.add(make_song())
    session = next(iter(server.visitors.sessions.values()))
    path = session.songs[1].path
    assert os.path.isfile(path)
    server.visitors.clean()
    assert os.path.isfile(path)
    expire(server)
    # Not while it's being used
    session.requests += 1
    server.visitors.clean()
    assert os.path.isfile(path)
    session.requests -= 1
    # The server does it by itself
    server._next_clean = 0
    for _ in range(100):
        if not os.path.exists(path):
            break
        time.sleep(0.05)
    assert not os.path.exists(path)
    status, _, content = visitor.get("/api/songs/0/analysis")
    assert status == 410 and b"Reload" in content
    assert visitor.songs() == ["Mindless_cut"]


def test_too_many_visitors(server, monkeypatch):
    monkeypatch.setattr(public, "MAX_VISITORS", 2)
    one, two, three = (Visitor(server) for _ in range(3))
    assert one.get("/api/songs/0/analysis")[0] == 410
    assert two.get("/api/songs/0/audio")[0] == 200
    assert three.get("/api/songs/0/audio")[0] == 200
    for session in server.visitors.sessions.values():
        session.requests += 1
    assert Visitor(server, False).get("/api/info")[0] == 503


def test_too_many_songs(server, monkeypatch):
    monkeypatch.setattr(public, "MAX_SONGS", 2)
    monkeypatch.setattr(public, "MAX_TOTAL_SONGS", 3)
    one, two, three = (Visitor(server) for _ in range(3))
    # The songs that aren't added don't count
    assert one.add(b"no", "text.txt")[0] == 400
    assert one.add(b"no", "fake.wav")[0] == 400
    assert [one.add(make_song())[0] for _ in range(3)] == [200, 200, 429]
    assert two.add(make_song())[0] == 200
    # Makes space with the oldest visitor that has songs
    assert three.add(make_song())[0] == 200
    assert one.get("/api/songs/0/analysis")[0] == 410
    assert len(two.songs()) == len(three.songs()) == 2


@pytest.mark.parametrize(
    "content, message",
    [
        (b"not audio", "can't be opened"),
        (make_song(601, 1000, subtype="PCM_U8"), "too long"),
    ],
)
def test_wrong_songs(server, content, message):
    visitor = Visitor(server)
    status, answer = visitor.add(content)
    assert status == 400 and message in answer["error"]
    session = next(iter(server.visitors.sessions.values()))
    assert os.listdir(session._uploads.name) == [] and session.uploads == 0


def test_large_song(server, monkeypatch):
    monkeypatch.setattr(public.PublicHandler, "max_upload", 1000)
    assert Visitor(server).add(make_song(0.1))[0] == 400


def test_hidden_errors(server, monkeypatch):
    visitor = Visitor(server)

    def fail(error):
        def segment(*args):
            raise error

        monkeypatch.setattr("msaf.ui.session.Song.segment", segment)

    fail(ValueError("/home/secret/path"))
    status, answer = visitor.segment()
    assert status == 500 and "secret" not in answer["error"]
    fail(DownbeatEstimatorNotFound("Install it"))
    assert "one frame per beat" in visitor.segment()[1]["error"]


def test_turns(server, monkeypatch):
    visitors = server.visitors
    visitor = Visitor(server)
    session = next(iter(visitors.sessions.values()))
    monkeypatch.setattr(public, "WAIT_SECONDS", 0.05)
    with visitors.turn:
        status, _, content = visitor.get("/api/songs/0/analysis")
        assert status == 503 and b"busy" in content
    assert visitors.waiting == session.waiting == 0
    monkeypatch.setattr(public, "MAX_WAITING_VISITOR", 1)
    song = session.songs[0]
    with visitors.take_turn(session, song):
        with pytest.raises(RequestError):
            with visitors.take_turn(session, song):
                pass
    assert visitor.get("/api/songs/0/analysis")[0] == 200


def test_memory(server):
    """Only the last song that was added keeps its audio in memory."""

    def kept(session, song):
        return {key[0] for key in session.songs[song].file_struct._memory}

    visitors = [Visitor(server), Visitor(server)]
    sessions = list(server.visitors.sessions.values())
    for visitor in visitors:
        assert visitor.add(make_song(4))[0] == 200
    assert visitors[0].get("/api/songs/1/beats")[0] == 200
    assert kept(sessions[0], 1) >= {"audio", "hpss", "beats"}
    # The ones of the command don't count
    assert visitors[1].get("/api/songs/0/analysis")[0] == 200
    assert "audio" in kept(sessions[0], 1)
    assert visitors[1].get("/api/songs/1/analysis")[0] == 200
    assert "beats" in kept(sessions[0], 1)
    assert not kept(sessions[0], 1) & {"audio", "hpss"}
    assert "audio" in kept(sessions[1], 1) and "audio" in kept(sessions[1], 0)
    # It can be used again
    assert visitors[0].get("/api/songs/1/analysis")[0] == 200
    sessions[0].close()
    assert not kept(sessions[0], 1) and "audio" in kept(sessions[0], 0)


def test_songs_are_deleted(server):
    """The audio is deleted after analyzing it, and it can be sent again."""
    visitor = Visitor(server)
    session = next(iter(server.visitors.sessions.values()))
    content = make_song(4)
    assert visitor.add(content)[0] == 200
    song, url = session.songs[1], "/api/songs/1"
    kept = song.file_struct._memory
    analysis = visitor.get(url + "/analysis")[2]
    similarity = visitor.get(url + "/similarity?feature=pcp")[2]
    first = visitor.segment(1, boundaries_id="cnn", labels_id=None, feature="pcp")[1]
    assert os.path.isfile(song.path) and "audio" in {key[0] for key in kept}

    assert visitor.send("POST", url + "/finish")[0] == 200
    assert os.listdir(os.path.dirname(song.path)) == []
    assert not {key[0] for key in kept} & {"audio", "hpss"}
    # What was computed is still there, also for other labels
    assert visitor.get(url + "/analysis")[2] == analysis
    assert visitor.get(url + "/similarity?feature=pcp")[2] == similarity
    params = dict(boundaries_id="cnn", feature="pcp")
    status, second = visitor.segment(1, labels_id="fmc2d", **params)
    assert status == 200 and len(second["segments"]) == len(first["segments"])
    assert visitor.get(url + "/jams/0")[0] == 200

    # The rest needs the audio
    for path in ("/audio", "/similarity?feature=mfcc"):
        status, _, answer = visitor.get(url + path)
        assert status == 409 and b"deleted" in answer
    assert visitor.send("POST", url + "/audio", b"not audio")[0] == 400
    assert visitor.send("POST", url + "/audio")[0] == 400
    assert not os.path.isfile(song.path)
    assert visitor.send("POST", url + "/audio", content)[0] == 200
    assert visitor.get(url + "/audio")[2] == content
    assert visitor.get(url + "/similarity?feature=mfcc")[0] == 200
    assert session.uploads == 1 and len(session.songs) == 2

    # The songs of the command are never deleted, nor the ones of other visitors
    assert visitor.send("POST", "/api/songs/0/finish")[0] == 200
    assert visitor.send("POST", "/api/songs/0/audio", content)[0] == 400
    assert visitor.get("/api/songs/0/audio")[0] == 200
    assert Visitor(server).send("POST", url + "/finish")[0] == 404
    assert os.path.isfile(song.path)


def test_delete_songs_in_use(server):
    """Songs are deleted when everything that was asked for has finished."""
    visitor = Visitor(server)
    visitor.add(make_song())
    visitors = server.visitors
    session = next(iter(visitors.sessions.values()))
    song = session.songs[1]
    with visitors.take_turn(session, song):
        assert visitor.send("POST", "/api/songs/1/finish")[0] == 200
        assert os.path.isfile(song.path)
    assert not os.path.isfile(song.path)
    assert not visitors._uses and not visitors._finished


def test_delete_idle_songs(server):
    """If the page is closed, it can't say that it has finished."""
    visitor = Visitor(server)
    visitor.add(make_song())
    session = next(iter(server.visitors.sessions.values()))
    session.last_use -= 60 * public.IDLE_AUDIO_MINUTES + 1
    server.visitors.clean()
    assert not os.path.isfile(session.songs[1].path)
    assert os.path.isfile(session.songs[0].path)
    assert len(visitor.songs()) == 2


def test_about():
    with public.PublicServer(
        Session(), host="127.0.0.1", about="https://a.b"
    ) as server:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        assert Visitor(server).info["about"] == "https://a.b"
        server.shutdown()


def test_command(monkeypatch, capsys):
    def stop(self):
        raise KeyboardInterrupt

    monkeypatch.setattr(public.PublicServer, "serve_forever", stop)
    monkeypatch.setattr(ui_server.webbrowser, "open", lambda url: pytest.fail(url))
    cli.main(["ui", "--public", SONG])
    assert "http://0.0.0.0:" in capsys.readouterr().out
