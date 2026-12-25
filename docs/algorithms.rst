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
.. automodule:: msaf.algorithms.cnn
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

Creating A New Algorithm
------------------------

An algorithm is a class that inherits from ``SegmenterInterface``, and from the mixins of the tasks that it can do::

    import numpy as np
    import msaf
    from msaf.algorithms import BoundaryMixin, SegmenterInterface

    class RegularSegmenter(BoundaryMixin, SegmenterInterface):
        """Segments of the same length."""

        algo_id = "regular"
        default_config = {"regular_length": 32}

        def processFlat(self):
            n_frames = len(self._preprocess())  # The features
            est_idxs = np.arange(0, n_frames - 1, self.config["regular_length"])
            est_idxs = np.append(est_idxs, n_frames - 1)
            return self._postprocess(est_idxs)

    boundaries, labels = msaf.process("my_song.mp3", boundaries_id="regular", labels_id="fmc2d")

It's available as soon as the class is defined, without adding it to MSAF, and it can be combined and evaluated as any other algorithm.
See `examples/custom_segmenter.py <https://github.com/urinieto/msaf/blob/main/examples/custom_segmenter.py>`_ for the complete example.

The mixins are:

* ``BoundaryMixin``: it finds the boundaries.
* ``LabelMixin``: it labels the segments. If the boundaries come from another algorithm, they're in ``self.in_bound_idxs``, which is ``None`` otherwise.
* ``HierarchicalMixin``: it can compute multiple layers of segments, in ``processHierarchical``.

And the class attributes:

* ``algo_id``: the identifier of the algorithm.
* ``default_config``: the parameters of the algorithm.
  Since the boundary and label algorithms share the same configuration, the parameter names must not exist in any other algorithm that can be combined with this one (e.g., use ``label_norm_feats`` instead of ``norm_feats`` in a label algorithm), nor be one of the names set by MSAF (``feature``, ``framesync``, ``hier``, ...; see ``msaf.input_output.RESERVED_CONFIG_KEYS``).
* ``barwise_config``: optional, parameters that change with the :ref:`barwise features <barwise>`.
* ``default_barwise``: optional, ``True`` if a boundary algorithm should use the barwise features by default.
* ``aliases``: optional, other identifiers of the same algorithm.

Adding It to MSAF
~~~~~~~~~~~~~~~~~

1. Create a directory in `msaf/algorithms <https://github.com/urinieto/msaf/tree/main/msaf/algorithms>`_ with the identifier of the algorithm.
2. Put the class in ``segmenter.py``, with the name ``Segmenter``, and its parameters in ``config.py``.
3. Import everything from both files in ``__init__.py``.
4. Import the directory in ``msaf/algorithms/__init__.py``, and add it to the options of ``default_bound_id`` or ``default_label_id`` in ``msaf/configdefaults.py``, and to this page.

The easiest way is to start from the directory of another algorithm.
