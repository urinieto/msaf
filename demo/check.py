"""Checks that a page works: python check.py https://my-page [--long]

It opens the example songs, and adds a new one: a very long one with --long, to
check the memory. It only needs Python.
"""
import io
import json
import random
import sys
import time
import urllib.request
import wave


def make_song(minutes, sr=16000):
    """Sections with different notes, and a beat, in a WAV file."""
    random.seed(0)
    beat = sr // 2
    notes = []
    for note in range(4):
        period = sr // (220 + 60 * note)
        samples = bytearray()
        for i in range(beat):
            level = 90 if i < 800 else 25
            noise = random.randint(-20, 20) if i < 800 else 0
            samples.append(128 + (level if i % period < period / 2 else -level) + noise)
        notes.append(bytes(samples))
    content = io.BytesIO()
    with wave.open(content, "wb") as song:
        song.setnchannels(1)
        song.setsampwidth(1)
        song.setframerate(sr)
        for i in range(int(minutes * 120)):
            section = i // 32
            song.writeframes(notes[(section + i % 2 * (section % 3)) % 4])
    return content.getvalue()


class Visitor:
    def __init__(self, url):
        self.url = url.rstrip("/")
        self.cookie = ""

    def ask(self, name, path, data=None, headers=None):
        headers = {"Cookie": self.cookie, **(headers or {})}
        request = urllib.request.Request(self.url + path, data, headers)
        start = time.time()
        with urllib.request.urlopen(request, timeout=600) as answer:
            content = answer.read()
            if answer.headers["Set-Cookie"]:
                self.cookie = answer.headers["Set-Cookie"].split(";")[0]
        print(f"{name}: {time.time() - start:.1f} s", flush=True)
        return content

    def use_song(self, song, boundaries="cnn", labels="fmc2d", feature="structembs"):
        path = f"/api/songs/{song}"
        assert json.loads(self.ask("  Open", path + "/analysis"))["duration"] > 0
        assert self.ask("  Similarity", path + f"/similarity?feature={feature}")
        options = dict(
            boundaries_id=boundaries, labels_id=labels, feature=feature, barwise=None
        )
        result = self.ask("  Sections", path + "/segment", json.dumps(options).encode())
        assert len(json.loads(result)["segments"]) > 1


def main():
    url = sys.argv[1]
    visitor = Visitor(url)
    for attempt in range(60):
        try:
            info = json.loads(visitor.ask("Page", "/api/info"))
            break
        except OSError:  # It's still starting
            time.sleep(1)
    else:
        sys.exit("The page doesn't answer")
    for song, name in enumerate(info["songs"]):
        print(name)
        visitor.use_song(song)
        visitor.use_song(song, "sf", "scluster", "mfcc")
    song = make_song(9.9 if "--long" in sys.argv else 3)
    added = visitor.ask("New song", "/api/songs", song, {"X-Name": "new.wav"})
    visitor.use_song(json.loads(added)["id"])
    print("Everything works")


if __name__ == "__main__":
    main()
