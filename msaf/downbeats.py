"""Estimation of the downbeats (i.e., the first beat of each bar), which are
needed to compute the barwise features.

It uses Beat This! (https://github.com/CPJKU/beat_this), which is optional:
MSAF doesn't install it.

Foscarin, F., Schlüter, J., & Widmer, G. (2024). Beat This! Accurate Beat
Tracking Without DBN Postprocessing. In Proc. of the 25th International Society
for Music Information Retrieval Conference.
"""
import functools

from msaf.exceptions import DownbeatEstimatorNotFound


@functools.lru_cache(maxsize=1)
def _get_model(model):
    """Loads the given model of Beat This!, and keeps it in memory."""
    try:
        import torch
        from beat_this.inference import Audio2Beats
    except ImportError as error:
        raise DownbeatEstimatorNotFound(
            "The barwise features (the default ones of cbm) need Beat This! to "
            'estimate the downbeats. Please install it (pip install "msaf[downbeats]"), '
            "use annotated beats (annot_beats=True), or use the features of "
            "each beat instead (barwise=False)."
        ) from error
    device = "cuda" if torch.cuda.is_available() else "cpu"
    return Audio2Beats(checkpoint_path=model, device=device, dbn=False)


def estimate_downbeats(audio, sr, model):
    """Estimates the downbeats with Beat This!

    Parameters
    ----------
    audio: np.array
        The (mono) audio signal.
    sr: int
        Sampling rate of the audio signal.
    model: str
        Name of the model of Beat This! (e.g., "small0" or "final0"). It's
        downloaded the first time it's used.

    Returns
    -------
    times: np.array
        Times of the estimated downbeats, in seconds.

    Raises
    ------
    DownbeatEstimatorNotFound
        If Beat This! isn't installed.
    """
    _, downbeats = _get_model(model)(audio, sr)
    return downbeats
