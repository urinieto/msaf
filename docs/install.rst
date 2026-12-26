Installation Instructions
=========================

The simplest way to install MSAF is through the Python Package Index (PyPI).  This
will ensure that all required dependencies are fulfilled.  This can be achieved by
executing the following command::

    pip install msaf

To use the ``cbm`` algorithm, or the :ref:`barwise features <barwise>` with any other one, without annotated beats, install MSAF with
`Beat This! <https://github.com/CPJKU/beat_this>`_, which estimates the downbeats::

    pip install "msaf[downbeats]"

The ``cnn`` algorithm and the ``structembs`` :ref:`embeddings <embeddings>` download their weights (about 15 MB each) the first time that they're used.
To use them without an internet connection, download `cnn-weights-v1.npz <https://github.com/urinieto/msaf/releases/download/cnn-weights-v1/cnn-weights-v1.npz>`_ and `structembs-weights-v1.npz <https://github.com/urinieto/msaf/releases/download/structembs-weights-v1/structembs-weights-v1.npz>`_ from another computer, and set the directory where they are::

    msaf.config.weights_dir = "my_weights"

To install the latest version from the source code instead::

    git clone https://github.com/urinieto/msaf.git
    cd msaf
    pip install .

Getting the Datasets
--------------------

The datasets of MSAF are included in a separate repo due to their heavy size.
They can be downloaded from `<https://github.com/urinieto/msaf-data>`_

Audio formats
-------------

MSAF can read the most common formats (e.g., WAV, FLAC, OGG, and MP3) without installing anything else.
For others, like M4A, install `ffmpeg <https://www.ffmpeg.org>`_ (e.g., with ``brew install ffmpeg`` on macOS, or ``apt install ffmpeg`` on Ubuntu).
