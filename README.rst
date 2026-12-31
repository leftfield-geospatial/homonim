|Tests| |codecov| |PyPI version| |conda-forge version| |docs| |License: AGPL v3|

Homonim
=======

.. image:: https://raw.githubusercontent.com/leftfield-geospatial/homonim/main/docs/readme_eg.webp
   :alt: example

.. description_start

Homonim provides a command line toolkit and Python API for correcting remotely sensed imagery to approximate surface reflectance.  It implements a form of spectral harmonisation, that adjusts for spatially varying atmospheric and anisotropic (BRDF) effects, by fusion with satellite surface reflectance data.

Homonim is useful for creating analysis-ready data, and for reducing seamlines and other visual artefacts in image mosaics.  It can be applied to multi-spectral drone, aerial and satellite imagery.

.. description_end

.. install_start

Installation
------------

To install from PyPI:

.. code:: shell

   pip install homonim

To install from conda-forge:

.. code:: shell

   conda install -c conda-forge homonim

.. install_end

Getting started
---------------

Command line interface
~~~~~~~~~~~~~~~~~~~~~~

.. cli_start

Homonim command line functionality is accessed through the commands:

-  ``fuse``: Correct images to surface reflectance.
-  ``compare``: Compare images with a reference.
-  ``stats``: Report parameter statistics.

Get help on Homonim with:

.. code:: shell

   homonim --help

and help on a Homonim command with:

.. code:: shell

   homonim <command> --help

.. cli_end

Examples
^^^^^^^^

Correct ``source.tif`` to surface reflectance by fusion with ``reference.tif``, using the default settings:

.. code:: shell

    homonim fuse source.tif reference.tif

Correct images matching ``source*.tif`` to surface reflectance by fusion with ``reference.tif``.  Use a 5 x 5 pixel kernel and the ``gain-blk-offset`` model for correction, and place corrected images in the ``./corrected`` directory:

.. code:: shell

    homonim fuse -k 5 5 -m gain-blk-offset -od ./corrected source*.tif reference.tif

Statistically compare ``source.tif`` and ``corrected.tif`` with ``reference.tif``.

.. code:: shell

   homonim compare source.tif corrected.tif reference.tif


API
~~~

Example
^^^^^^^

Surface reflectance correction of an aerial image using a Sentinel-2 reference:

..
    The code below is copied from docs/examples/api_example and # [*] comments removed

.. api_example_start

.. code:: python

   from homonim import Model, RasterFuse

   # urls of source and reference test images
   url_root = (
      'https://raw.githubusercontent.com/leftfield-geospatial/homonim/main/tests/data/'
   )
   src_file = url_root + 'source/ngi_rgb_byte_1.tif'
   ref_file = url_root + 'reference/sentinel2_b432_byte.tif'

   # path to corrected file to create
   corr_file = './corrected.tif'

   # correct src_file to surface reflectance by fusion with ref_file, using the
   # gain_blk_offset model and a kernel of 5 x 5 pixels.
   with RasterFuse(src_file, ref_file) as fuse:
      fuse.process(corr_file, Model.gain_blk_offset, (5, 5), overwrite=True)

.. api_example_end

Reference imagery
~~~~~~~~~~~~~~~~~

`Geedim <https://github.com/leftfield-geospatial/geedim>`_ can be used as a companion tool for acquiring cloud-free reference imagery.  Alternatively, satellite imagery is available from a number of sources, including the `Google <https://developers.google.com/earth-engine/datasets>`_, `Amazon <https://aws.amazon.com/earth/>`_ and `Microsoft <https://planetarycomputer.microsoft.com/catalog>`_ repositories.

Documentation
-------------

Documentation is hosted at `https://homonim.readthedocs.io <https://homonim.readthedocs.io/>`__.

Naming
------

Homonim is shorthand for *homogenise image* and is a reference to `the paper <https://www.researchgate.net/publication/328317307_Radiometric_homogenisation_of_aerial_images_by_calibrating_with_satellite_data>`_ on which it is based.

License
-------

Homonim is licensed under the terms of the `AGPLv3 <https://www.gnu.org/licenses/agpl-3.0.en.html>`__. This project is developed in collaboration with `InnovUS <https://www.innovus.co.za/>`__ at Stellenbosch University, alternative licenses can be arranged by `contacting <mailto:info@innovus.co.za>`__ them.

Citation
--------

Please cite use of the code as:

- Harris, D., & Van Niekerk, A. (2019). Radiometric homogenisation of aerial images by calibrating with satellite data. *International Journal of Remote Sensing*, *40(7)*, 2623–2647. https://doi.org/10.1080/01431161.2018.1528404

Bibtex::

    @article{doi:10.1080/01431161.2018.1528404,
        author = {Dugal Harris and Adriaan Van Niekerk},
        title = {Radiometric homogenisation of aerial images by calibrating with satellite data},
        journal = {International Journal of Remote Sensing},
        volume = {40},
        number = {7},
        pages = {2623-2647},
        year  = {2019},
        publisher = {Taylor & Francis},
        doi = {10.1080/01431161.2018.1528404},
        URL = {https://doi.org/10.1080/01431161.2018.1528404},
    }


.. |Tests| image:: https://github.com/leftfield-geospatial/homonim/actions/workflows/run-unit-tests.yml/badge.svg
   :target: https://github.com/leftfield-geospatial/homonim/actions/workflows/run-unit-tests.yml
.. |codecov| image:: https://codecov.io/gh/leftfield-geospatial/homonim/branch/main/graph/badge.svg?token=A01698K96C
   :target: https://codecov.io/gh/leftfield-geospatial/homonim
.. |License: AGPL v3| image:: https://img.shields.io/badge/License-AGPL_v3-blue.svg
   :target: https://www.gnu.org/licenses/agpl-3.0
.. |PyPI version| image:: https://img.shields.io/pypi/v/homonim?color=blue
   :target: https://pypi.org/project/homonim/
.. |conda-forge version| image:: https://img.shields.io/conda/vn/conda-forge/homonim.svg?color=blue
   :alt: conda-forge
   :target: https://anaconda.org/conda-forge/homonim
.. |docs| image:: https://readthedocs.org/projects/homonim/badge/?version=latest
   :target: https://homonim.readthedocs.io/en/latest/?badge=latest
