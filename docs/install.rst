Installation Instructions
=========================

The simplest way to install MSAF is through the Python Package Index (PyPI).  This
will ensure that all required dependencies are fulfilled.  This can be achieved by
executing the following command::

    pip install msaf

To use the ``cbm`` algorithm, or the :ref:`barwise features <barwise>` with any other one, without annotated beats, install MSAF with
`Beat This! <https://github.com/CPJKU/beat_this>`_, which estimates the downbeats::

    pip install "msaf[downbeats]"

The ``cnn`` algorithm and the ``structuralembs`` :ref:`embeddings <embeddings>` download their weights (about 15 MB each) the first time that they're used.
To use them without an internet connection, download `cnn-weights-v1.npz <https://github.com/urinieto/msaf/releases/download/cnn-weights-v1/cnn-weights-v1.npz>`_ and `structuralembs-weights-v1.npz <https://github.com/urinieto/msaf/releases/download/structuralembs-weights-v1/structuralembs-weights-v1.npz>`_ from another computer, and set the directory where they are::

    msaf.config.weights_dir = "my_weights"

To install the latest version from the source code instead::

    git clone https://github.com/urinieto/msaf.git
    cd msaf
    pip install .

Getting the Datasets
--------------------

The datasets of MSAF are included in a separate repo due to their heavy size.
They can be downloaded from `<https://github.com/urinieto/msaf-data>`_

Additional notes for OS X
-------------------------

By default, Numpy is compiled against the Accelerate Framework by Apple.
While this framework is remarkably fast, Apple `does not want you to fork()
without exec <http://mail.scipy.org/pipermail/numpy-discussion/2012-August/063589.html>`_, which may result in nasty crashes when using more than one thread (``-j > 1``).

The solution is to use an alternative framework, like OpenBLAS, and link it to
Numpy instead of the Accelerate Framework.
There is a nice explanation to do so `here <http://stackoverflow.com/a/14391693/777706>`_.

ffmpeg
------

To fuel `audioread` with more audio-decoding power, you can install *ffmpeg* which
ships with many audio decoders.

You can use *homebrew* to install the program by calling
`brew install ffmpeg` or get a binary version from their website https://www.ffmpeg.org.
