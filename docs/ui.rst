.. _ui:

Visualizer
==========

MSAF has a web page to listen to songs, see their structure, and compare algorithms::

    msaf ui song.mp3

It opens in your browser, but it runs on your computer: the songs never leave it.
You can give it multiple songs, folders, or a whole dataset, or nothing at all, and add the songs from the page::

    msaf ui my_songs/ another_song.wav
    msaf ui

To stop it, press Ctrl+C in the terminal.

There's also `an online demo <https://msaf-778830887104.us-central1.run.app>`_, to try it without installing anything.
In this one, the songs that you add are sent to the server, and deleted as soon as they have been analyzed.

Comparing Algorithms
--------------------

Choose the algorithms and the :ref:`features <features>`, and click on *Find sections*.
Each result is a new row, so that they're easy to compare.
The sections with the same label have the same color, and the colors of the different rows are matched, since the labels of the algorithms are arbitrary.

Click on a section to listen to it.
With *Play a click at each boundary*, you hear a click at each boundary of the selected row (click on the name of another one to select it).
The space bar plays and pauses the song, and the arrows move 5 seconds.

If the song is in a :ref:`dataset <datasets>`, the first row has its annotated sections, and the others have their scores (see :ref:`eval`): the F-measure of the boundaries at 3 and 0.5 seconds (F@3 and F@0.5), and the ones of the labels (PWF and Sf).

``cnn`` was trained with most of these songs, so its scores are too high here: see the :ref:`benchmark <benchmark>` for the ones on songs that it wasn't trained with.

The results aren't saved, unlike the ones of ``msaf.process``.
To save them, use the *CSV* or *JAMS* links of each row.

Self-Similarity
---------------

The square below compares each moment of the song with all the others, using the selected features.
The sections with a homogeneous sound look like blocks, and the ones that repeat look like diagonal lines.
The lines on top are the boundaries of the selected row.

Options
-------

* ``--port``: port of the page. By default, it's a free one.
* ``--no-browser``: don't open the browser, only print the address.
* ``--cache-dir``: folder to save the features, so that opening the same songs again is faster.
* ``--public``: to host the page, see below.

Hosting the Page
----------------

By default, only your computer can open the page.
With ``--public``, anybody who can reach the server can::

    msaf ui --public --port 8080 example_songs/

* The page starts by asking for a song. The songs of the command are examples that all the visitors can open, but they only see their own results. To open them without any computations, use the ``precompute`` method of ``msaf.ui.session.Song``, as the script of the `demo <https://github.com/urinieto/msaf/blob/main/demo/prepare.py>`_ does.
* The songs that they add are private, and they're deleted as soon as they have been analyzed (or 5 minutes later, if the page is closed before). The page plays its own copy, and sends it again if another algorithm needs it. The results are deleted when the page hasn't been used for 30 minutes.
* There are limits: songs of up to 10 minutes and 30 MB, 5 per visitor, and one computation at a time.

With ``--about URL``, the page has a link to another one, for instance with the credits of the songs.

The server doesn't use HTTPS by itself, so it has to be behind a proxy that does, like the ones of the hosting services.
A song of 10 minutes needs about 3 GB of memory.

The `demo folder <https://github.com/urinieto/msaf/tree/main/demo>`_ has a container with some example songs, and the steps to host it on Google Cloud Run.
