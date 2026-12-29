Changes

v1.0.0 (release candidate)
--------------------------

**Before upgrading:** the default boundary algorithm is now `cnn` instead of `sf`, and the default features are `structembs` instead of `pcp`, also in `msaf.eval.process`. To get the previous ones, use `msaf.process(..., boundaries_id="sf", feature="pcp")`, or set `default_bound_id = sf` and `default_feature = pcp` in the config. The new ones download their weights (about 30 MB) the first time.

* New `cnn` boundary algorithm: convolutional neural networks based on the ones of Ullrich et al. (2014) and Grill & Schlüter (2015). It's the most accurate one in all the datasets of the :doc:`benchmark`, especially at 0.5 seconds. Its weights (16 MB) are downloaded the first time that it's used
* New `structembs` features, the embeddings of a neural network trained without annotations, based on McCallum (2019) (see :ref:`embeddings`). In the :doc:`benchmark`, `cbm`, `foote`, `cnmf`, and `siplca` find better boundaries with them than with `pcp`. Its weights (15 MB) are downloaded the first time that it's used
* New interface for the algorithms: they're classes that inherit from `SegmenterInterface` and the mixins `BoundaryMixin`, `LabelMixin`, and `HierarchicalMixin`, with their identifier and parameters. They're available as soon as they're defined, also with multiple processes (#45). To update an algorithm of your own, see :ref:`allalgorithms`: `algo_id`, `is_boundary_type`, and `is_label_type` are no longer read from its module
* New visualizer: `msaf ui` opens a web page to listen to songs, see their structure, and compare algorithms. It runs locally, and it doesn't need any other packages (see :ref:`ui`)
* `msaf ui --public` hosts the visualizer for other people, with private songs and limits. The songs are deleted as soon as they have been analyzed. The `demo` folder of the repository has a container to do so. Its example songs can be computed in advance, with `msaf.ui.session.Song.precompute`
* `levy` is an alias of `cc`
* `cc`, `siplca`, and `vmo` can be the default algorithms in the config
* `default_feature` option in the config
* `hier=True` with an algorithm that doesn't support it raises an error that says so
* `cnmf` gives the same results with the same NumPy random seed, like the other algorithms (`msaf.process` sets it when processing a single file)
* Fixed a crash when processing several tracks in parallel right after installing MSAF, if the features of the first one were already saved
* Fixed the evaluation of the boundaries: the rounding errors of the JAMS files duplicated some of the annotated ones, so the hit rates of all the algorithms were slightly low (F-measure at 3 seconds: about 0.01 in BeatlesTUT, 0.005 or less in SPAM and SALAMI)
* Fixed a crash with the features of tracks whose annotated beats are longer than the audio
* The :doc:`benchmark` includes the Harmonix set
* The collections can have FLAC files, which were ignored
* Fixed a crash in the beat tracking of clips of about one second or less
* `pcp` uses `librosa.cqt`, since `librosa.hybrid_cqt` will be removed in librosa 2.0. The features change slightly, but the scores of the algorithms don't change significantly
* NumPy 1.24 or later is needed: the matrix products of NumPy 1.23 are wrong on some recent Intel processors (Xeon 6), and so were the results of the algorithms
* Fixed `plotting.plot_boundaries` and `plotting.plot_labels`, which failed with most of the algorithms, without `algo_ids`, and when all the segments had the same label
* Removed code that no longer worked: the `dirichlet` option of `fmc2d` (it needs a class that scikit-learn removed) and `plotting.plot_tree` (it needs a class that mir_eval removed)

v0.3.0
------

**Before upgrading:** the features are no longer saved by default, and `cbm` needs Beat This! or annotated downbeats. The results of the other algorithms are the same as with v0.2.0.

New:

* Barwise features, with `barwise=True`: a row for each bar. The downbeats are estimated with Beat This! (`pip install "msaf[downbeats]"`), or read from the annotations (#175)
* `msaf.process` accepts audio that is already loaded: `msaf.process(audio, sr=sr)` (#66)
* `cache_dir` option in `msaf.process` and in the config, to save the features (#206)

Changes:

* The features aren't saved by default. To save them, use `cache_dir`. Previous versions saved them in the `features` directory of the dataset, or in `.features_msaf_tmp.json`: to keep using the ones of a dataset, set its `features` directory as the `cache_dir`
* `cbm` uses the barwise features by default, which are the ones it was designed for, and is much more accurate with them. It needs Beat This! or annotated downbeats, unless `barwise=False` (#208)
* Removed the `features_tmp_file` and `dataset.features_dir` config options
* `scluster` and `olda` no longer load the audio and estimate its beats several times

Fixes:

* Fixed the beat-synchronous `log_mel` features, which were synchronized to the beats twice
* Fixed a crash of `scluster` in tracks without any repetitions

v0.2.0
------

**The results change in this version:** the same track can get different segments than with v0.1.84, so scores of different versions aren't comparable. Run the algorithms again if you have saved estimations. The feature files of previous versions still work.

New:

* `cc` algorithm: Constrained Clustering, by Levy & Sandler (#187)
* `siplca` algorithm: Shift-Invariant PLCA, by Weiss & Bello (#187)
* :doc:`Benchmark <benchmark>` of the algorithms, and the `examples/benchmark.py` script to run it (#199)
* `examples/compare_2016.py` script, which compares the results with the ones of the ISMIR 2016 paper (#194)
* `msaf.config.dataset.references_validation` option, to choose how the references are validated (#185)
* `framesync_features` and `framesync_times` properties in `Features` (#188)

Changes in the results:

* Beat-synchronous features: the boundaries are no longer placed one beat late (#193)
* The last boundary is no longer doubled (#178)
* `gt` boundaries: the annotated boundaries are returned as they are, instead of aligned to the beats, and they also work without a label algorithm (#178, #182)
* `sf`: follows the paper more closely, and always analyzes the frame-synchronous features. Its parameters are different (#188)
* `scluster`: uses fewer neighbors, chooses the number of labels by the duration of the track (`scluster_k=None`), and merges short segments (#183, #197)
* `cnmf`: log-normalizes the pitch class features (#195)
* `fmc2d`: uses 6 labels instead of 4 (#196)
* `vmo`: no longer puts a boundary on almost every beat (#198)
* Labels are assigned to given boundaries by the most common label, instead of the median (#192)

Fixes:

* Crash when processing several tracks in parallel right after installing MSAF (#202)
* Hierarchical `vmo`, which always failed (#181)
* `scluster`, `cnmf`, and `olda` on very short tracks (#186, #189, #190)
* `olda` no longer reports every error as a short file (#180)
* The algorithms no longer modify the features when normalizing them (#191)
* Parameters with the same name in two algorithms raise an error (#184)

Installation:

* Requires Python 3.10 or newer, and more recent versions of the dependencies (#203)
* No longer needs `cvxopt`, `enum34`, `audioread`, `decorator`, or `seaborn` (#176, #177, #203)
* `pyproject.toml` replaces `setup.py` (#203)
* Removed `msaf.feat_dict` and `msaf.__email__`, which weren't used, and the `resample` extra (#174, #203)

v0.1.84
-------

* Multibeat features: several samples of the features per beat, with `multibeat=True` (#162)
* `plot_one_track` plots the reference of the selected annotator (#172)

v0.1.83
-------

* `scluster`: spectral decomposition that doesn't need a symmetric Laplacian (#171)

v0.1.82
-------

* `scluster`: fixed the numerical errors caused by an asymmetric recurrence matrix (#170)

v0.1.81
-------

* Added the `cbm` boundary algorithm (#153)
* Added the Mel and log-Mel spectrogram features (#156)
* Custom features: `feature` can be a subclass of `msaf.features.Features` (#139)
* Example of adding a segmenter from outside the package (#152)
* Progress logging in collection mode (#138)
* The sonified audio is saved with 16 bits (#141)
* Compatibility with recent versions of SciPy, NumPy, librosa, and Python (#164, #169)

v0.1.80
-------

* Compatibility with more recent versions of SciPy and NumPy
* GitHub Actions instead of Travis
* Better installation instructions

v0.1.70
-------

* Compatibility with Librosa 0.6.0 when computing CQTs.
* Added VMO algorithm.
* Modified quick-guide with clearer example for evaluation.

v0.1.61
-------

* Fixed hierarchical boundaries, which didn't work on JAMS 0.3.0.

v0.1.6
------

* Added `framesync` parameter to `compute_features.py` script example
* `joblib` was repeated in the requirements. Fixed
* Updated PyPi docs strings such that it shows that MSAF if Python 3.56 compatible
* Making `configparser` compatible with Python 2.7
* Using latest `scluster` method, from McFee's code [here](https://github.com/bmcfee/lsd_viz)
* Adopted code to JAMS 0.3.0.

v0.1.51
-------

* JAMS bug supposedly fixed in v0.1.5 was not really fixed. Fixed now. Alrighten.

v0.1.5
------

* Fixed bug tha threw a `TypeError` if multiple algorithms were run in a single JAMS file with `None` and other label_ids in it
* Added new `vmo` oracle segmentation method (by Cheng-i Wang, thanks!)
* Adapting sonify function to latest numpy
* Using KMeans from sklearn instead of scipy for 2D-FMC. Results are better
* Making sure we are never using more number of clusters than number of segments for 2D-FMC
* Added new parameter `2dfmc_offset` in the 2D-FMC method
* Using np.inf normalization for 2D-FMC now, since it seems to yield better results (at least for Beatles TUT)
* Padding beat-sync features now, seems to fix potential misalignment of boundaries. Some algorithms (2D-FMC, CNMF) seem to yield better results now
* Modified features file: two new fields may be addeed: `est_beatsync_times` and `ann_beatsync_times`.
* The member variable `_framesync_times` in the `Features` was never updated. Fixed it

v0.1.4
------

* Included Python 3.5 in the metadata
* Removed old functions from i/o module that nobody should be using
* cleanued up code for reading/writing estimations (just a tiny bit)
* Unit tested i/o module

v0.1.3
------

* Fixed bug of selecting framesync features
* OLDA and Scluster hierarchies are consistent now (first element in hierarchy in the highest in both algorithms; this was also true for Scluster before this fix)
* Warning message is displayed if jams file exists but can't be read during features computation
* If two algorithms used at the same time have the same name, and AssertionError is raised
* Fixed normalization problem: now algorithms have independent normalization parameters
* Adding `out_file` variable in main process function of the eval module
* Reporting proper weighted F-measure for the perceptual Hit Rate
* Fixed bug of annotator id not correctly passed to hierarchical evaluation function
* More unit tests
* Added script to upload to Pypi

v0.1.2
------

* Adapting code to librosa 0.5
* Improved coveralls (starting testing plots)
* Allowing computation of label algorithms for each layer of hierarchical boundaries
* Removed old notebooks that were either useless or belonged to `msaf-data`
* Removed old `ds-name` references, improving code health

v0.1.1
------

* Fixed plotting issues
* Fixed bug regarding old variable `ds_name`

v0.1.0
------

* New features: Tempogram
* Added proper configuration module (à la Theano)
* Added coveralls
* More thorough unit testing
* Proper documentation in Sphinx
* Features code more modular: easier to manage and to include new features
* Fixed a bunch of bugs


v0.0.1
------

* Initial release
