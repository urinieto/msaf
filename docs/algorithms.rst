.. _allalgorithms:

Algorithms
==========

MSAF comes with two types of algorithms: *boundary detection* and *label clustering* algorithms.
Below, the included algorithms are discussed and classified based on these two categories.
Note that some algorithms can actually approach both subproblems.

The Constrained Clustering and Shift-Invariant PLCA algorithms used to be in the
`msaf-gpl repo <https://github.com/urinieto/msaf-gpl>`_ due to their GPL license, and
are now included in MSAF as new implementations, based on their papers.

Boundary Algorithms
-------------------

.. automodule:: msaf.algorithms.cbm
.. automodule:: msaf.algorithms.cc
.. automodule:: msaf.algorithms.foote
.. automodule:: msaf.algorithms.cnmf
.. automodule:: msaf.algorithms.olda
.. automodule:: msaf.algorithms.scluster
.. automodule:: msaf.algorithms.sf
.. automodule:: msaf.algorithms.siplca
.. automodule:: msaf.algorithms.vmo

Label Algorithms
----------------

.. automodule:: msaf.algorithms.cc
    :no-index:
.. automodule:: msaf.algorithms.fmc2d
.. automodule:: msaf.algorithms.cnmf
    :no-index:
.. automodule:: msaf.algorithms.scluster
    :no-index:
.. automodule:: msaf.algorithms.siplca
    :no-index:
.. automodule:: msaf.algorithms.vmo
    :no-index:

Adding A New Algorithm to MSAF
------------------------------

To include a new algorithm in MSAF, the following steps should be performed:

    1. Create new directory in the `algorithms <https://github.com/urinieto/msaf/tree/master/msaf/algorithms>`_ directory with the desired algorithm name.
    2. Create 3 new files in this new directory: ``__init__.py``, ``config.py``, and ``segmenter.py``.
    3. The ``__init__.py`` file should import everything from the new ``config.py`` and ``segmenter.py`` files.
    4. The ``config.py`` should contain the following variables:

        * ``config``: variable with the parameters of the algorithm.
          Since the boundary and label algorithms share the same configuration, the parameter names must not exist in any other algorithm that can be combined with this one (e.g., use ``label_norm_feats`` instead of ``norm_feats`` in a label algorithm), nor be one of the names set by MSAF (``feature``, ``framesync``, ``hier``, ...; see ``msaf.input_output.RESERVED_CONFIG_KEYS``).
        * ``config_barwise``: optional, parameters that change with the :ref:`barwise features <barwise>`.
        * ``default_barwise``: optional, ``True`` if a boundary algorithm should use the barwise features by default.
        * ``algo_id``: string with the algorithm identifier.
        * ``is_boundary_type``: boolean that determines whether the algorithm allows boundary detection.
        * ``is_label_type``: boolean that determines whether the algorithm allows labeling.

    5. The ``segmenter.py`` should contain a class ``Segmenter`` that inherits from ``SegmenterInterface`` and implements the method ``processFlat``. This is where the main algorithm is implemented.

In the folder `examples/segmenter <https://github.com/urinieto/msaf/tree/main/examples/segmenter>`_ an example of a new algorithm is included, and `examples/custom_segmenter.py <https://github.com/urinieto/msaf/blob/main/examples/custom_segmenter.py>`_ shows how to run it without adding it to MSAF.
The easiest way to add a new algorithm to MSAF is to copy and paste the example directory to use it as the base code of the new algorithm.
