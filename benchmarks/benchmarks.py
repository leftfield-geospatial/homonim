"""Performance and memory benchmarking."""

import functools
import subprocess
from collections.abc import Sequence
from inspect import getsourcefile
from pathlib import Path
from typing import Any

import ee
import geedim as gd  # noqa
import orthority as oty
import rasterio as rio
import yappi
from orthority import common

from homonim import RasterCompare, RasterFuse, version

bench_path = Path(getsourcefile(lambda: None)).parent

yappi.LINESEP = '\n'  # prevent double newlines in yappi output
mag_src_path = Path('D:/OneDrive/Data/Leftfield/test/orthority')
ssd_src_path = Path('C:/Temp/Leftfield/test/orthority')
src_path: Path = mag_src_path
mag_out_path = Path('D:/Temp')
out_path: Path = mag_out_path
fuse_func_names = [
    'RasterFuse.process',
    'RasterFuse._process_block',
    'RasterFuse._read',
    'from_rio_dataset',
    'RasterArray.to_rio_dataset',
    'RasterArray.reproject',
    '_build_overviews',
    'RefSpaceModel.fit',
    'RefSpaceModel.apply',
    'SrcSpaceModel.fit',
    'SrcSpaceModel.apply',
]
compare_func_names = [
    'RasterCompare.process',
    'RasterCompare._read',
    'get_block_sums',
    'RasterCompare._get_image_stats',
    'from_rio_dataset',
    'RasterArray.reproject',
]
loops = 5
# reduce max_block_mem from default to have >> blocks than cpus
max_block_mem = 25


def _yappi_filter_by_names(x: yappi.YFuncStat, names: Sequence[str] = ()) -> bool:
    """Filtering callback for yappi.get_func_stats()."""
    return any(name == x.name for name in names)


def _purge_ram():
    """Purge RAM with RAMMap (requires admin privileges)."""
    # don't use the -Ew option which writes working sets to pagefile.sys and results
    # in some apps reading their working sets back while benchmarks are running
    rammap = str(bench_path.joinpath('rammap.exe'))
    for option in ['-Em', '-E0', '-Et']:
        subprocess.run([rammap, option])


def _create_bench_files() -> tuple[Path, Path]:
    """Create an orthorectified NGI source image, and Sentinel-2 reference if they
    don't exist already.
    """
    ngi_path = src_path.joinpath('ngi')
    src_file = ngi_path.joinpath('3324c_2015_1004_05_0182_RGBN.tif')
    ortho_file = out_path.joinpath(f'{src_file.stem}_ORTHO.tif')
    ref_file = out_path.joinpath('s2_ref.tif')

    if not ortho_file.exists():
        # orthorectify src_file to create the source image
        dem_file = ngi_path.joinpath('x3324cb_2015_L3a.tif')
        cameras = oty.FrameCameras(
            ngi_path.joinpath('int_param.yaml'), ngi_path.joinpath('ext_param.csv')
        )
        camera = cameras.get(src_file)
        ortho = oty.Ortho(src_file, dem_file, camera)
        # 1m resolution for benchmarks to run in a reasonable time
        ortho.process(ortho_file, resolution=(1, 1), progress=True, overwrite=True)

    if not ref_file.exists():
        # download reference (in same CRS as src_file so it is not reprojected with
        # WarpedVRT)
        ee.Initialize()
        im = ee.Image('COPERNICUS/S2_HARMONIZED/20151003T075826_20151003T082014_T35HKC')
        with rio.open(ortho_file) as ds:
            crs = ds.crs.to_wkt()
            region = ee.Geometry.Rectangle(ds.bounds, proj=crs, evenOdd=False)
        prep_im = im.gd.prepareForExport(
            crs=crs, region=region, scale=20, resampling='bilinear', dtype='uint16'
        )
        prep_im.gd.toGeoTIFF(ref_file, overwrite=True)

    return ortho_file, ref_file


def fuse_bench_func(
    init_kwargs: dict[str, Any] | None = None,
    process_kwargs: dict[str, Any] | None = None,
):
    """Benchmarking func() to fuse the NGI source and Sentinel-2 reference images."""
    src_file, ref_file = _create_bench_files()
    # purge cached disk reads etc
    _purge_ram()
    # delete any previous corrected file
    corr_file = out_path.joinpath(f'{src_file.stem}_CORR.tif')
    corr_file.unlink(missing_ok=True)
    yield
    with RasterFuse(src_file, ref_file, **(init_kwargs or {})) as fuse:
        fuse.process(corr_file, **(process_kwargs or {}))
    yield
    assert corr_file.exists()


def compare_bench_func(
    init_kwargs: dict[str, Any] | None = None,
    process_kwargs: dict[str, Any] | None = None,
):
    """Benchmarking func() to compare NGI source and Sentinel-2 reference images."""
    src_file, ref_file = _create_bench_files()
    # purge cached disk reads etc
    _purge_ram()
    yield
    with RasterCompare(src_file, ref_file, **(init_kwargs or {})) as compare:
        compare.process(**(process_kwargs or {}))
    yield


def fuse_pc_ref_bench_params() -> dict[str, Any]:
    """Return bench_func() parameters for fusing with proc_crs=ref and
    model=gain-blk-offset.
    """
    filter_callback = functools.partial(_yappi_filter_by_names, names=fuse_func_names)
    return dict(
        func=functools.partial(
            fuse_bench_func,
            dict(proc_crs='ref', ref_bands=(4, 3, 2, 8)),
            dict(
                model='gain-blk-offset',
                kernel_shape=(5, 5),
                max_block_mem=max_block_mem,
                r2_inpaint_thresh=None,
            ),
        ),
        name='fuse-pc-ref',
        loops=loops,
        filter_callback=filter_callback,
        write_pstat=True,
    )


def fuse_pc_src_bench_params() -> dict[str, Any]:
    """Return bench_func() parameters for fusing with proc_crs=src and
    model=gain-offset.
    """
    filter_callback = functools.partial(_yappi_filter_by_names, names=fuse_func_names)
    return dict(
        func=functools.partial(
            fuse_bench_func,
            dict(proc_crs='src', ref_bands=(4, 3, 2, 8)),
            dict(
                model='gain-offset',
                kernel_shape=(15, 15),
                max_block_mem=max_block_mem,
                # turn off R2 inpainting which acquires the GIL
                r2_inpaint_thresh=None,
            ),
        ),
        name='fuse-pc-src',
        loops=loops,
        filter_callback=filter_callback,
        write_pstat=True,
    )


def compare_pc_ref_bench_params() -> dict[str, Any]:
    """Return bench_func() parameters for comparing with proc_crs=ref."""
    filter_callback = functools.partial(
        _yappi_filter_by_names, names=compare_func_names
    )
    return dict(
        func=functools.partial(
            compare_bench_func,
            dict(proc_crs='ref', ref_bands=(4, 3, 2, 8)),
            dict(max_block_mem=max_block_mem),
        ),
        name='compare-pc-ref',
        loops=loops,
        filter_callback=filter_callback,
        write_pstat=True,
    )


def compare_pc_src_bench_params() -> dict[str, Any]:
    """Return bench_func() parameters for comparing with proc_crs=src."""
    filter_callback = functools.partial(
        _yappi_filter_by_names, names=compare_func_names
    )
    return dict(
        func=functools.partial(
            compare_bench_func,
            dict(proc_crs='src', ref_bands=(4, 3, 2, 8)),
            dict(max_block_mem=max_block_mem),
        ),
        name='compare-pc-src',
        loops=loops,
        filter_callback=filter_callback,
        write_pstat=True,
    )


def run_benchmarks(params: Sequence[dict[str, Any]]) -> None:
    """Run benchmarks defined by a sequence of ``bench_func()`` parameter
    dictionaries.
    """
    print(f'Homonim version: {version.__version__}')
    # from https://stackoverflow.com/a/21901260
    git_rev = subprocess.check_output(['git', 'rev-parse', '--short', 'HEAD'])
    git_rev = git_rev.decode('utf8').strip()
    print(f'Current git commit: {git_rev}\n', flush=True)
    for param in params:
        common.bench_func(**param)


if __name__ == '__main__':
    params = [
        fuse_pc_ref_bench_params(),
        fuse_pc_src_bench_params(),
        compare_pc_ref_bench_params(),
        compare_pc_src_bench_params(),
    ]
    run_benchmarks(params)
