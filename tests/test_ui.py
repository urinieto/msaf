"""Tests of the web page (msaf ui)."""
import json
import os
import runpy
import shutil
import socket
import sys
import threading
from http.client import HTTPConnection
from urllib.parse import quote

import jams
import numpy as np
import pytest
import soundfile

import msaf
from msaf import cli
from msaf.ui import server as ui_server
from msaf.ui.session import Session, find_songs, label_name

SARGON = os.path.join("fixtures", "Sargon_test")
SONG = os.path.join(SARGON, "audio", "Mindless_cut.mp3")


class Client:
    """Sends requests as the page."""

    def __init__(self, server):
        self.port = server.server_address[1]

    def send(self, method, path, body=None, headers=None):
        connection = HTTPConnection("127.0.0.1", self.port, timeout=120)
        connection.request(method, path, body, headers or {})
        response = connection.getresponse()
        content = response.read()
        connection.close()
        return response.status, dict(response.getheaders()), content

    def get(self, path, headers=None):
        return self.send("GET", path, headers=headers)

    def segment(self, song=0, **params):
        defaults = dict(boundaries_id="foote", labels_id="fmc2d", feature="pcp")
        body = json.dumps({**defaults, "barwise": None, **params})
        status, _, content = self.send("POST", f"/api/songs/{song}/segment", body)
        return status, json.loads(content)


@pytest.fixture(scope="module")
def client():
    session = Session([SARGON])
    with ui_server.Server(session) as server:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        yield Client(server)
        server.shutdown()
    session.close()


def test_find_songs(tmp_path):
    assert SONG in find_songs(SARGON)
    assert find_songs(SONG) == [SONG]
    assert find_songs(str(tmp_path)) == []
    with pytest.raises(FileNotFoundError):
        find_songs("nothing")


def test_label_name():
    assert [label_name(i) for i in (-1, 0, 25, 26, 53)] == ["", "A", "Z", "A1", "B2"]


@pytest.mark.parametrize("path", ["/", "/ui.js", "/ui.css"])
def test_page(client, path):
    status, headers, content = client.get(path)
    assert status == 200
    assert len(content) > 1000
    assert "default-src 'self'" in headers["Content-Security-Policy"]


def test_info(client):
    info = json.loads(client.get("/api/info")[2])
    assert info["version"] == msaf.__version__
    assert "foote" in info["boundaries"] and "fmc2d" in info["labels"]
    assert "pcp" in info["features"]
    assert info["default_boundaries"] == "cnn"
    assert info["default_feature"] == "structembs"
    assert "Mindless_cut" in info["songs"]


def test_song(client):
    analysis = json.loads(client.get("/api/songs/0/analysis")[2])
    assert analysis["duration"] > 60
    assert 500 < len(analysis["waveform"]) <= 1600
    assert max(analysis["waveform"]) == 1
    assert len(analysis["references"][0]) > 2
    assert set(analysis["references"][0][0]) == {"start", "end", "label"}

    beats = json.loads(client.get("/api/songs/0/beats")[2])
    assert len(beats) > 50 and beats == sorted(beats)

    matrix = np.frombuffer(
        client.get("/api/songs/0/similarity?feature=mfcc")[2], np.uint8
    )
    matrix = matrix.reshape(480, 480)
    np.testing.assert_array_equal(matrix, matrix.T)
    assert np.all(np.diag(matrix) == 255) and matrix.min() == 0


def test_segment(client):
    """The same sections as msaf.process, without saving them."""
    est_file = msaf.io.FileStruct(SONG).est_file
    if os.path.exists(est_file):
        os.remove(est_file)
    songs = json.loads(client.get("/api/info")[2])["songs"]
    song = songs.index("Mindless_cut")
    status, result = client.segment(song)
    assert status == 200
    assert not os.path.exists(est_file)
    params = dict(boundaries_id="foote", labels_id="fmc2d", feature="pcp")
    times, labels = msaf.process(SONG, **params)
    np.testing.assert_allclose([x["start"] for x in result["segments"]], times[:-1])
    assert [x["label"] for x in result["segments"]] == [label_name(x) for x in labels]
    scores = result["scores"][0]
    expected = msaf.eval.process(SONG, **params)
    for metric in ("HitRate_3F", "HitRate_0.5F", "PWF", "Sf"):
        assert scores[metric] == pytest.approx(expected[metric].iloc[0])

    # Without labels
    _, unlabeled = client.segment(song, labels_id=None)
    assert {x["label"] for x in unlabeled["segments"]} == {""}
    assert "PWF" not in unlabeled["scores"][0]

    # Export
    status, headers, content = client.get(f"/api/songs/{song}/jams/{result['id']}")
    assert status == 200 and "Mindless_cut.jams" in headers["Content-Disposition"]
    annotation = jams.JAMS(**json.loads(content)).annotations[0]
    assert annotation["sandbox"]["boundaries_id"] == "foote"
    assert len(annotation["data"]) == len(result["segments"])


@pytest.mark.parametrize(
    "value, start, end",
    [("bytes=10-19", 10, 20), ("bytes=100-", 100, None), ("bytes=-50", -50, None)],
)
def test_audio_ranges(client, value, start, end):
    path = find_songs(SARGON)[0]
    with open(path, "rb") as f:
        audio = f.read()
    status, headers, content = client.get("/api/songs/0/audio")
    assert (status, content) == (200, audio)
    status, headers, content = client.get("/api/songs/0/audio", {"Range": value})
    assert (status, content) == (206, audio[start:end])
    assert headers["Content-Range"].endswith(f"/{len(audio)}")


def test_add_song(client, tmp_path):
    path = tmp_path / "noise.wav"
    soundfile.write(path, 0.1 * np.random.RandomState(0).randn(5 * 22050), 22050)
    name = '../../ñoise "1".wav'
    status, _, content = client.send(
        "POST", "/api/songs", path.read_bytes(), {"X-Name": quote(name)}
    )
    assert status == 200
    song = json.loads(content)["id"]
    assert json.loads(client.get("/api/info")[2])["songs"][song] == 'ñoise "1"'
    analysis = json.loads(client.get(f"/api/songs/{song}/analysis")[2])
    assert analysis["duration"] == 5 and analysis["references"] == []
    status, result = client.segment(song)
    assert status == 200 and result["scores"] == []
    status, headers, _ = client.get(f"/api/songs/{song}/jams/{result['id']}")
    assert status == 200 and quote("ñoise") in headers["Content-Disposition"]


@pytest.mark.parametrize(
    "path, status",
    [
        ("/nothing", 404),
        ("/../server.py", 404),
        ("/api/songs/99/analysis", 404),
        ("/api/songs/0/nothing", 404),
        ("/api/songs/0/jams/99", 404),
        ("/api/songs/0/similarity?feature=nothing", 400),
    ],
)
def test_wrong_requests(client, path, status):
    result, _, content = client.get(path)
    assert result == status
    assert json.loads(content)["error"]


def test_wrong_posts(client):
    assert client.segment(boundaries_id="nothing")[0] == 400
    assert client.segment(labels_id="nothing")[0] == 400
    assert client.send("POST", "/api/songs/0/segment", "{}")[0] == 400
    assert client.send("POST", "/api/songs/0/segment")[0] == 400
    assert client.send("POST", "/api/nothing", "{}")[0] == 404
    assert client.send("POST", "/api/songs", b"", {"X-Name": "a.wav"})[0] == 400
    status, _, content = client.send("POST", "/api/songs", b"1", {"X-Name": "a.txt"})
    assert status == 400 and "isn't an audio file" in json.loads(content)["error"]
    assert client.get("/api/songs/0/audio", {"Range": "bytes=999999999-"})[0] == 416


def test_errors(client, monkeypatch):
    """The page shows the message of the errors of MSAF."""

    def fail(*args):
        raise ValueError("Something failed")

    monkeypatch.setattr("msaf.ui.session.Song.get_beats", fail)
    status, _, content = client.get("/api/songs/0/beats")
    assert (status, json.loads(content)) == (500, {"error": "Something failed"})


@pytest.mark.parametrize(
    "headers", [{"Host": "example.com"}, {"Origin": "http://example.com"}]
)
def test_other_pages_are_refused(client, headers):
    """Not even the ones that are open in the same browser."""
    assert client.get("/api/info", headers)[0] == 403
    port = client.port
    assert client.get("/api/info", {"Origin": f"http://localhost:{port}"})[0] == 200


def test_uploads_are_deleted():
    session = Session()
    path = session.upload_path("song.mp3")
    shutil.copy(SONG, path)
    session.close()
    assert not os.path.exists(path)


def test_uploads_in_use(monkeypatch, caplog):
    """In Windows, the files that are open can't be deleted."""
    session = Session()
    cleanup = session._uploads.cleanup

    def fail():
        raise PermissionError("In use")

    monkeypatch.setattr(session._uploads, "cleanup", fail)
    session.close()
    assert "Couldn't delete the temporary songs: In use" in caplog.text
    cleanup()


def test_interrupted_upload(client):
    """A song that isn't received completely isn't added."""
    songs = json.loads(client.get("/api/info")[2])["songs"]
    header = (
        f"POST /api/songs HTTP/1.1\r\nHost: 127.0.0.1:{client.port}\r\n"
        "X-Name: partial.wav\r\nContent-Length: 1000\r\n\r\n"
    )
    with socket.create_connection(("127.0.0.1", client.port), timeout=10) as page:
        page.sendall(header.encode() + b"only this")
        page.shutdown(socket.SHUT_WR)
        assert page.recv(100) == b""  # Closed, without an answer
    assert json.loads(client.get("/api/info")[2])["songs"] == songs


def test_module_command(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["msaf", "--version"])
    monkeypatch.delitem(sys.modules, "msaf.cli")
    with pytest.raises(SystemExit) as error:
        runpy.run_module("msaf.cli", run_name="__main__")
    assert error.value.code == 0
    assert msaf.__version__ in capsys.readouterr().out


def test_command(monkeypatch, capsys):
    opened = []
    monkeypatch.setattr(ui_server.webbrowser, "open", opened.append)

    def stop(self):
        raise KeyboardInterrupt

    monkeypatch.setattr(ui_server.Server, "serve_forever", stop)
    cli.main(["ui", SONG])
    assert opened[0].startswith("http://127.0.0.1:")
    assert opened[0] in capsys.readouterr().out
    cli.main(["ui", "--no-browser"])
    assert len(opened) == 1

    with pytest.raises(SystemExit) as error:
        cli.main(["ui", "nothing.mp3"])
    assert error.value.code == 1
    assert "File or folder not found: nothing.mp3" in capsys.readouterr().err


def test_wrong_barwise(client):
    assert client.segment(barwise="yes")[0] == 400


def test_precompute(tmp_path, monkeypatch):
    """Everything that was computed before is read, with the same results."""
    options = [
        ("foote", None, "pcp", None),
        ("foote", "fmc2d", "pcp", False),
        ("foote", "fmc2d", "mfcc", None),
    ]
    cache_dir = str(tmp_path / "cache")
    live = Session([SONG]).songs[0]
    song = Session([SONG], cache_dir).songs[0]
    song.precompute(
        cache_dir, boundaries=["foote"], labels=["fmc2d"], features=["pcp", "mfcc"]
    )
    monkeypatch.setattr("msaf.input_output.FileStruct.load_audio", None)
    monkeypatch.setattr("msaf.run.run_algorithms", None)
    monkeypatch.setattr("msaf.ui.session.Features", None)
    session = Session([SONG], cache_dir)
    saved = session.songs[0]
    monkeypatch.setattr(session, "lock", None)  # It doesn't wait for its turn
    with ui_server.Server(session) as server:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        page = Client(server)
        analysis = json.loads(page.get("/api/songs/0/analysis")[2])
        beats = json.loads(page.get("/api/songs/0/beats")[2])
        similarity = page.get("/api/songs/0/similarity?feature=mfcc")[2]
        results = [
            page.segment(boundaries_id=b, labels_id=l, feature=f, barwise=w)[1]
            for b, l, f, w in options
        ]
        jams = page.get("/api/songs/0/jams/1")[2]
        server.shutdown()
    monkeypatch.undo()

    assert analysis == live.analyze() and beats == live.get_beats()
    assert similarity == live.compute_similarity("mfcc").tobytes()
    assert results == [live.segment(*params) for params in options]
    names = [x["data"] for x in json.loads(jams)["annotations"]]
    assert names == [x["data"] for x in json.loads(live.export_jams(1))["annotations"]]
    assert not saved.is_saved(
        "segment", boundaries_id="sf", labels_id=None, feature="pcp", barwise=None
    )


def test_old_precomputed_songs(tmp_path, monkeypatch):
    """What another version computed, or for another song, isn't used."""
    cache_dir = str(tmp_path)
    song = Session([SONG], cache_dir).songs[0]
    options = dict(boundaries=["foote"], labels=["fmc2d"], features=["pcp"])
    song.precompute(cache_dir, **options)
    assert Session([SONG], cache_dir).songs[0].is_saved("beats")
    monkeypatch.setattr("os.path.getsize", lambda path: 1)
    assert not Session([SONG], cache_dir).songs[0].is_saved("beats")
    monkeypatch.undo()
    monkeypatch.setattr(msaf, "__version__", "another")
    assert not Session([SONG], cache_dir).songs[0].is_saved("beats")
