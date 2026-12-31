Background
==========

This section provides a basic guide to the functioning and use of Homonim.

Reference image
---------------

.. image:: background_eg.webp
   :alt: example

Homonim fuses a source image and reference surface reflectance image to create a corrected image.  The reference must be supplied by the user, and is usually a satellite image at a coarser resolution than the source.  For best results, the reference should meet these criteria:

- **Co-location**: bounds of the reference image should overlap those of the source, and source and reference should be ortho-rectified / co-registered.
- **Concurrency**: source and reference capture dates should be close in time, with minimal land cover change between them.
- **Spectral similarity**: the reference should contain bands whose spectral responses overlap with those of the source.

Satellite programs, such as Landsat, Sentinel-2, and MODIS, provide suitable reference imagery freely to the public.  Geedim_ can be used as a companion tool to Homonim for acquiring cloud/shadow-free reference imagery from these, and other programs.  Geedim_ acquired imagery includes metadata that is used by Homonim to automate spectral band matching.  Alternatively, satellite imagery is available from a number of sources including the `Google <https://developers.google.com/earth-engine/datasets>`_, `Amazon <https://aws.amazon.com/earth/>`_ and `Microsoft <https://planetarycomputer.microsoft.com/catalog>`_ repositories.

.. note::
    The `regression modelling <tutorials/regression_modelling.ipynb>`_ and `drone correction <tutorials/drone_correction.ipynb>`_ tutorials include sections showing the use of Geedim_ for downloading reference imagery.

Source image
------------

Any orthorectified, multi-spectral source imagery can be used with Homonim, including drone, aerial and satellite imagery. Source images should  preferably be provided to Homonim without gamma correction or colour balancing type adjustments.  If this is not possible, Homonim should still improve surface reflectance accuracy.

Fusion
------

Models describing the surface reflectance relationship between source and reference are fitted at each pixel location inside a small kernel (window).  After fitting, Homonim produces the corrected image by applying the models to the source.  From the user perspective, the model and kernel shape are the main parameters for configuring fusion.

Block processing
~~~~~~~~~~~~~~~~

Spatially matching blocks of the source and reference images are processed concurrently in a thread pool.

Model
~~~~~

The following linear model variants are available for correcting to surface reflectance.

- ``gain`` : Gain-only model, suitable for haze-free and zero offset images (i.e. images where a surface reflectance of zero corresponds to a pixel value of ± zero).
- ``gain-blk-offset``: Gain-only model applied to offset normalised image blocks.  Suitable for most source - reference combinations.
- ``gain-offset``: Gain and offset model.  The most accurate model, but sensitive to differences between source and reference, such as shadowing and land cover changes.  Suitable for well-matched source - reference image pairs.

The derivation of the linear model approximation is given in the `paper <https://www.researchgate.net/publication/328317307_Radiometric_homogenisation_of_aerial_images_by_calibrating_with_satellite_data>`_.

Broadly speaking, gain compensates for atmospheric absorption and anisotropic (BRDF) effects, and offset (when present) compensates for atmospheric reflectance and haze.  Offset-compensated effects tend to vary gradually and over large spatial scales.  Gain-compensated effects vary over smaller spatial scales, especially for low altitude imagery and heterogeneous land cover.  The ``gain-blk-offset`` option models this behaviour with kernel-scale gain, and block-scale offset.  It can be seen as a compromise between the ``gain`` and ``gain-offset`` options.

Kernel shape
~~~~~~~~~~~~

The kernel shape is the (height, width) of the kernel in pixels of the :attr:`~homonim.RasterFuse.proc_crs` image.  In the default situation, where :attr:`~homonim.RasterFuse.proc_crs` = :attr:`~homonim.enums.ProcCrs.auto`, kernel shape will be in pixels of the lowest resolution of the source and reference images.

The scale of variation that correction can adjust for is roughly the size of the kernel.  Larger kernels are less susceptible to over-fitting on noisy data, but provide lower resolution correction.

The minimum kernel shape is model dependent.  For the two parameter :attr:`~homonim.enums.Model.gain_offset` model, the kernel should contain at least two pixels.  It can contain only one pixel for the single parameter :attr:`~homonim.enums.Model.gain` and :attr:`~homonim.enums.Model.gain_blk_offset` models.  The default value of ``(5, 5)`` will work reasonably well with the :attr:`~homonim.enums.Model.gain_blk_offset` model and most source - reference image combinations.  Kernels larger than ``(5, 5)`` are recommended for the :attr:`~homonim.enums.Model.gain_offset` model, to avoid over-fitting.

.. _Geedim: https://github.com/leftfield-geospatial/geedim
