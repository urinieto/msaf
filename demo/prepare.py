"""Prepares the page when its container is built, so that it's fast afterwards."""
import os

import pooch

from msaf.base import features_registry
from msaf.ui.session import Session

# Example songs of librosa. The licenses need their credits: see README.md
URL = "https://librosa.org/data/audio/"
SONGS = {
    "Karissa Hobbs - Let's Go Fishin' (CC BY-NC-SA).ogg": (
        "Karissa_Hobbs_-_Lets_Go_Fishin.hq.ogg",
        "85901bde0bc5f2cad28acb83487ccf99bd6908d7359f1a449fd799d8bebb3319",
    ),
    "Kevin MacLeod - Dance of the Sugar Plum Fairy (CC BY).ogg": (
        "Kevin_MacLeod_-_P_I_Tchaikovsky_Dance_of_the_Sugar_Plum_Fairy.hq.ogg",
        "f062221a56a227cdb7c067cf2e6ac0e250a50012f7693ca0c8e31f05f83e49b1",
    ),
    "Kevin MacLeod - Vibe Ace (CC BY).ogg": (
        "Kevin_MacLeod_-_Vibe_Ace.hq.ogg",
        "73d6443ef90a7c022f164e5aa90e56c2291585930b39b1656d0765abbc1f1779",
    ),
}


def main():
    folder = os.path.abspath("songs")
    for name, (file_name, sha256) in SONGS.items():
        pooch.retrieve(URL + file_name, f"sha256:{sha256}", name, folder)
    session = Session([folder], cache_dir=os.path.abspath("features"))
    info = session.get_info()
    for song in session.songs:
        song.analyze()
        song.get_beats()
        for feature in sorted(features_registry):
            song.compute_similarity(feature)
            song.segment("foote", "fmc2d", feature, False)
        # Downloads the weights, and compiles the code of the algorithms
        for boundaries in info["boundaries"]:
            song.segment(boundaries, None, info["default_feature"], False)
        print("Ready:", song.name)
    session.close()


if __name__ == "__main__":
    main()
