"""Prepares the page when its container is built, so that it's fast afterwards.

It downloads the example songs, and computes everything that the page can ask for
about them. That takes a while: with --quick, it only does it for the default
algorithms and features (the page computes the rest when it's needed).
"""
import os
import sys

import pooch
from joblib import Parallel, delayed

import msaf
from msaf.ui.session import Session

# The licenses need the credits of the songs: see README.md
SARGON = (
    "https://raw.githubusercontent.com/urinieto/msaf-data/"
    "07290e631752967eeca821958c4b962307d98949/Sargon/"
)
LIBROSA = "https://librosa.org/data/audio/"
FILES = {
    "audio/Sargon - Shattered World.mp3": (
        SARGON + "audio/02-Sargon-Shattered%20World.mp3",
        "832fa9b52d14eebd4cffe7d1504c550614a4e7fc76a99b0e280c8c4fb1a42833",
    ),
    "references/Sargon - Shattered World.jams": (
        SARGON + "references/02-Sargon-Shattered%20World.jams",
        "c9feeb57a04e2299bcaa751ead56c37d74fe696a6ee4b2d11e002600e55a787d",
    ),
    "audio/Kevin MacLeod - Dance of the Sugar Plum Fairy (CC BY).ogg": (
        LIBROSA
        + "Kevin_MacLeod_-_P_I_Tchaikovsky_Dance_of_the_Sugar_Plum_Fairy.hq.ogg",
        "f062221a56a227cdb7c067cf2e6ac0e250a50012f7693ca0c8e31f05f83e49b1",
    ),
    "audio/Kevin MacLeod - Vibe Ace (CC BY).ogg": (
        LIBROSA + "Kevin_MacLeod_-_Vibe_Ace.hq.ogg",
        "73d6443ef90a7c022f164e5aa90e56c2291585930b39b1656d0765abbc1f1779",
    ),
}
SONGS_DIR = os.path.abspath("songs")
CACHE_DIR = os.path.abspath("features")


def prepare(path, quick):
    # With all the options, it's much faster to keep the features in memory than to
    # read them from the folder each time
    session = Session([path], CACHE_DIR if quick else None)
    song = session.songs[0]
    options = {}
    if quick:
        options = dict(
            boundaries=[msaf.config.default_bound_id],
            labels=["fmc2d"],
            features=[msaf.config.default_feature],
        )
    song.precompute(CACHE_DIR, **options)
    session.close()
    print("Ready:", song.name, flush=True)


def main():
    quick = "--quick" in sys.argv
    for name, (url, sha256) in FILES.items():
        folder, file_name = os.path.split(os.path.join(SONGS_DIR, name))
        pooch.retrieve(url, f"sha256:{sha256}", file_name, folder)
    paths = [song.path for song in Session([SONGS_DIR]).songs]
    # One by one with the default algorithms, which download the weights
    for path in paths:
        prepare(path, quick=True)
    if quick:
        # Compiles the code of all the algorithms, and saves the features
        song = Session(paths[-1:], CACHE_DIR).songs[0]
        info = Session().get_info()
        for boundaries in info["boundaries"]:
            song.segment(boundaries, None, info["default_feature"], False)
    else:
        n_jobs = os.cpu_count()
        Parallel(n_jobs)(delayed(prepare)(path, quick=False) for path in paths)


if __name__ == "__main__":
    main()
