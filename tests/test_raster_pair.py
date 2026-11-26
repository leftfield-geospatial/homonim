# Copyright Leftfield Geospatial
#
# This file is part of Homonim.
#
# Homonim is free software: you can redistribute it and/or modify it under the terms
# of the GNU Affero General Public License as published by the Free Software
# Foundation, either version 3 of the License, or (at your option) any later version.
#
# Homonim is distributed in the hope that it will be useful, but WITHOUT ANY
# WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A
# PARTICULAR PURPOSE.  See the GNU Affero General Public License for more details.
#
# You should have received a copy of the GNU Affero General Public License along with
# Homonim. If not, see <https://www.gnu.org/licenses/>.
from collections.abc import Callable
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import pytest
import rasterio as rio
from pytest import FixtureRequest
from rasterio import MemoryFile
from rasterio.enums import Resampling
from rasterio.errors import RasterioIOError
from rasterio.windows import Window

from homonim import utils
from homonim.enums import ProcCrs
from homonim.errors import HomonimError, HomonimWarning
from homonim.raster_pair import RasterPairReader


@pytest.mark.parametrize(
    'src_file, ref_file, expected_proc_crs',
    [
        ('src_file_50cm_float', 'src_file_100cm_float', ProcCrs.ref),
        ('src_file_100cm_float', 'src_file_50cm_float', ProcCrs.src),
    ],
)
def test_init(
    src_file: str, ref_file: str, expected_proc_crs: ProcCrs, request: FixtureRequest
):
    """Test initialisation and proc_crs resolution."""
    src_file: Path = request.getfixturevalue(src_file)
    ref_file: Path = request.getfixturevalue(ref_file)
    rp = RasterPairReader(src_file, ref_file)
    assert rp.proc_crs == expected_proc_crs
    assert rp.src_bands == (1,)
    assert rp.ref_bands == (1,)

    with rio.open(src_file) as src_im, rio.open(ref_file) as ref_im:
        assert rp._src_win == Window(0, 0, *src_im.shape[::-1])
        assert rp._ref_win == Window(0, 0, *ref_im.shape[::-1])


def test_ctx(src_file_100cm_float: Path):
    """Test context management."""
    with RasterPairReader(src_file_100cm_float, src_file_100cm_float) as rp:
        assert not rp._src_im.closed
        assert not rp._ref_im.closed
        assert not rp.closed

    assert rp._src_im.closed
    assert rp._ref_im.closed
    assert rp.closed


def test_no_coverage_error(src_file_100cm_float, landsat_ref_file):
    """Test an error is raised when the reference does not overlap the source."""
    with pytest.raises(HomonimError, match='does not overlap'):
        _ = RasterPairReader(src_file_100cm_float, landsat_ref_file)


def test_partial_coverage_warning(src_file_100cm_float, src_file_partial_100cm_float):
    """Test a warning is raised when the reference partially covers the source."""
    with pytest.warns(HomonimWarning, match='does not fully cover'):
        _ = RasterPairReader(src_file_100cm_float, src_file_partial_100cm_float)


def test_band_count_error(file_rgba, file_byte):
    """Test an error is raised when there are more source than reference bands."""
    with pytest.raises(HomonimError, match='fewer non-alpha bands'):
        _ = RasterPairReader(file_rgba, file_byte)


def test_block_shape_error(src_file_100cm_float):
    """Test an error is raised when the block shape is smaller than the overlap."""
    # test auto block shape smaller than overlap
    with RasterPairReader(src_file_100cm_float, src_file_100cm_float) as rp:
        with pytest.raises(HomonimError, match='less than or equal to the overlap'):
            _ = list(rp._block_pairs(overlap=(5, 5), max_block_mem=1.0e-4))


def test_non_nup_error(src_file_100cm_float, src_file_sup_100cm_float):
    """Test non North-up images raise errors."""
    with pytest.raises(HomonimError, match='North-up'):
        with RasterPairReader(src_file_100cm_float, src_file_sup_100cm_float):
            pass
    with pytest.raises(HomonimError, match='North-up'):
        with RasterPairReader(src_file_sup_100cm_float, src_file_100cm_float):
            pass


def test_ctx_closed_error(src_file_100cm_float):
    """Test that using a closed context raises an error."""
    rp = RasterPairReader(src_file_100cm_float, src_file_100cm_float)
    bp = next(iter(rp._block_pairs()))
    rp.close()
    with pytest.raises(RuntimeError, match='closed'):
        _ = list(rp._block_pairs())
    with pytest.raises(RuntimeError, match='closed'):
        _ = rp._read(bp)
    with pytest.raises(RuntimeError, match='closed'):
        with rp:
            pass


# common parameterss for _block_pairs() tests
block_pair_params = [
    # ~full coverage
    ('src_file_45cm_float', 'src_file_100cm_float', (0, 0), 1.0e-3),
    ('src_file_45cm_float', 'src_file_100cm_float', (2, 2), 1.0e-3),
    ('src_file_45cm_float', 'src_file_100cm_float', (0, 0), 2.0e-4),
    ('src_file_45cm_float', 'src_file_100cm_float', (1, 1), 2.0e-4),
    ('src_file_100cm_float', 'src_file_45cm_float', (0, 0), 1.0e-3),
    ('src_file_100cm_float', 'src_file_45cm_float', (2, 2), 1.0e-3),
    ('src_file_100cm_float', 'src_file_45cm_float', (0, 0), 2.0e-4),
    ('src_file_100cm_float', 'src_file_45cm_float', (1, 1), 2.0e-4),
    # different CRSs
    ('src_file_45cm_float', 'src_file_wgs84_100cm_float', (2, 2), 1.0e-3),
    ('src_file_45cm_float', 'src_file_wgs84_100cm_float', (0, 0), 2.0e-4),
    ('src_file_wgs84_100cm_float', 'src_file_45cm_float', (2, 2), 1.0e-3),
    ('src_file_wgs84_100cm_float', 'src_file_45cm_float', (0, 0), 2.0e-4),
    # partial coverage
    ('src_file_45cm_float', 'src_file_partial_100cm_float', (2, 2), 1.0e-3),
    ('src_file_45cm_float', 'src_file_partial_100cm_float', (0, 0), 2.0e-4),
    ('src_file_partial_100cm_float', 'src_file_45cm_float', (2, 2), 1.0e-3),
    ('src_file_partial_100cm_float', 'src_file_45cm_float', (0, 0), 2.0e-4),
]


@pytest.mark.parametrize(
    'src_file, ref_file, overlap, max_block_mem', block_pair_params
)
def test_block_pair_continuity(
    src_file: str,
    ref_file: str,
    overlap: tuple[int, int],
    max_block_mem: float,
    request: FixtureRequest,
):
    """Test the continuity and overlap of block pairs for different source and reference
    etc. combinations.
    """
    src_file: Path = request.getfixturevalue(src_file)
    ref_file: Path = request.getfixturevalue(ref_file)

    def compare_blocks(
        block: Window,
        prev_block: Window,
        overlap: tuple[int, int] = (0, 0),
        compare: Callable = np.equal,
    ) -> bool:
        """Test block continuity."""
        # NOTE: max_block_mem and overlap should be chosen so that only the last
        # column or row of in_blocks gets cropped to the image window, otherwise
        # prev_block.width / prev_block.height below will be cropped for preceding
        # column(s) / row(s), and the compare will fail
        if block.row_off == prev_block.row_off:  # blocks in the same row
            return compare(
                block.col_off, prev_block.col_off + prev_block.width - 2 * overlap[1]
            )
        else:
            return compare(
                block.row_off, prev_block.row_off + prev_block.height - 2 * overlap[0]
            )

    with RasterPairReader(src_file, ref_file) as rp:
        # Create lists of compare_blocks() parameters for each block in a BlockPair.
        block_names = ['src_in_block', 'ref_in_block', 'src_out_block', 'ref_out_block']
        # source / reference resolution scale
        scale = np.array(rp._src_im.res) / np.array(rp._ref_im.res)
        if rp.proc_crs is ProcCrs.ref:
            # the src_in_block can overlap by more than overlap (scaled to ref
            # space), the other blocks should be exact
            overlaps = [overlap / scale, overlap, (0, 0), (0, 0)]
            compares = [np.less_equal, np.equal, np.equal, np.equal]
        else:
            # the ref_in_block can overlap by more than overlap (scaled to src
            # space), the other blocks should be exact
            overlaps = [overlap, overlap * scale, (0, 0), (0, 0)]
            compares = [np.equal, np.less_equal, np.equal, np.equal]

        block_pairs = list(
            rp._block_pairs(overlap=overlap, max_block_mem=max_block_mem)
        )
        prev_bp = block_pairs[0]
        for bp in block_pairs[1:]:
            if bp.band_i == prev_bp.band_i:
                # compare each block type with its previous version
                for block_name, overlap_, compare in zip(
                    block_names, overlaps, compares, strict=True
                ):
                    block = getattr(bp, block_name)
                    prev_block = getattr(prev_bp, block_name)
                    assert compare_blocks(block, prev_block, overlap_, compare), (
                        prev_block,
                        block,
                        block_name,
                    )
            else:
                assert bp.band_i == prev_bp.band_i + 1
            prev_bp = bp


@pytest.mark.parametrize(
    'src_file, ref_file, overlap, max_block_mem', block_pair_params
)
def test_block_pair_coverage(
    src_file: str,
    ref_file: str,
    overlap: tuple[int, int],
    max_block_mem: float,
    request: FixtureRequest,
):
    """Test that blocks cover image windows for different source and reference etc.
    combinations.
    """
    src_file: Path = request.getfixturevalue(src_file)
    ref_file: Path = request.getfixturevalue(ref_file)

    with RasterPairReader(src_file, ref_file) as rp:
        # create image windows of expected coverage for each block type:
        #  - proc_in_blocks and proc_out_blocks are formed first and should exactly
        #    cover proc_win
        #  - other_in_blocks are expanded from proc_in_blocks extents, so should cover
        #    proc_win converted to the 'other' grid and expanded
        #  - other_out_blocks are rounded from proc_out_blocks extents, so should cover
        #    proc_win converted to the 'other' grid and rounded
        if rp.proc_crs is ProcCrs.ref:
            src_win = rp._src_im.window(*rp._ref_im.window_bounds(rp._ref_win))
            src_win = src_win.crop(*rp._src_im.shape)
            windows = dict(
                src_in_block=utils.expand_window_to_grid(src_win),
                ref_in_block=rp._ref_win,
                src_out_block=utils.round_window_to_grid(src_win),
                ref_out_block=rp._ref_win,
            )
        else:
            ref_win = rp._ref_im.window(*rp._src_im.window_bounds(rp._src_win))
            ref_win = ref_win.crop(*rp._ref_im.shape)
            windows = dict(
                src_in_block=rp._src_win,
                ref_in_block=utils.expand_window_to_grid(ref_win),
                src_out_block=rp._src_win,
                ref_out_block=utils.round_window_to_grid(ref_win),
            )

        # create and set coverage masks to True where they are covered
        cover_masks = {
            k: np.zeros((w.height, w.width), dtype='bool') for k, w in windows.items()
        }
        im_offs = {k: (w.row_off, w.col_off) for k, w in windows.items()}
        for bp in rp._block_pairs(overlap=overlap, max_block_mem=max_block_mem):
            for block_name in cover_masks:
                block_ranges = getattr(bp, block_name).toranges()
                mask_slices = [
                    slice(br[0] - io, br[1] - io)
                    for br, io in zip(block_ranges, im_offs[block_name], strict=True)
                ]
                cover_masks[block_name][*mask_slices] = True

        for block_name, cover_mask in cover_masks.items():
            assert cover_mask.all(), block_name


@pytest.mark.parametrize(
    'src_file, ref_file, overlap, max_block_mem', block_pair_params
)
def test_block_pair_io(
    src_file: str,
    ref_file: str,
    overlap: tuple[int, int],
    max_block_mem: float,
    request: FixtureRequest,
):
    """
    Test block pairs can be read, reprojected and written as RasterArrays without
    loss of data.

    This is more an integration test with RasterArray than a RasterPairReader unit
    test. It simulates the way RasterArrays are reprojected in *KernelModel.
    """
    src_file: Path = request.getfixturevalue(src_file)
    ref_file: Path = request.getfixturevalue(ref_file)

    # test reprojections from src->ref->src when proc_crs is ref, and from
    # ref->src->ref when proc_crs is src, to simulate RefSpaceModel and SrcSpaceModel
    # reprojections
    with ExitStack() as stack:
        rp = stack.enter_context(RasterPairReader(src_file, ref_file))
        src_mf = stack.enter_context(MemoryFile())
        ref_mf = stack.enter_context(MemoryFile())
        downsampling = Resampling.average
        upsampling = Resampling.cubic_spline
        ref_sampling = utils.get_resampling(
            rp._src_im.res, rp._ref_im.res, downsampling, upsampling
        )
        src_sampling = utils.get_resampling(
            rp._ref_im.res, rp._src_im.res, downsampling, upsampling
        )

        # NOTE: if downsampling is not average both src_win and ref_win should be
        # rounded
        # create image windows of expected coverage for *_out_blocks (see comments in
        # test_block_pair_coverage())
        if rp.proc_crs is ProcCrs.ref:
            src_win = rp._src_im.window(*rp._ref_im.window_bounds(rp._ref_win))
            src_win = src_win.crop(*rp._src_im.shape)
            src_win = utils.round_window_to_grid(src_win)
            ref_win = rp._ref_win
        else:
            ref_win = rp._ref_im.window(*rp._src_im.window_bounds(rp._src_win))
            ref_win = ref_win.crop(*rp._ref_im.shape)
            ref_win = utils.round_window_to_grid(ref_win)
            src_win = rp._src_win

        # reproject and write to memory files
        src_profile = rp._src_im.meta.copy()
        src_profile.update(driver='GTiff')
        ref_profile = rp._ref_im.meta.copy()
        ref_profile.update(driver='GTiff')
        with (
            src_mf.open(**src_profile) as test_src_im,
            ref_mf.open(**ref_profile) as test_ref_im,
        ):
            for bp in rp._block_pairs(overlap=overlap, max_block_mem=max_block_mem):
                src_ra, ref_ra = rp._read(bp)

                if rp.proc_crs is ProcCrs.ref:
                    ref_ra_ = src_ra.reproject_like(ref_ra, resampling=ref_sampling)
                    src_ra_ = ref_ra_.reproject_like(src_ra, resampling=src_sampling)
                    ref_ra_.to_rio_dataset(test_ref_im, window=bp.ref_out_block)
                    src_ra_.to_rio_dataset(test_src_im, window=bp.src_out_block)
                else:
                    src_ra_ = ref_ra.reproject_like(src_ra, resampling=src_sampling)
                    ref_ra_ = src_ra_.reproject_like(ref_ra, resampling=ref_sampling)
                    src_ra_.to_rio_dataset(test_src_im, window=bp.src_out_block)
                    ref_ra_.to_rio_dataset(test_ref_im, window=bp.ref_out_block)

        # test the memory files contain the same valid areas as the original source /
        # reference files
        with rio.open(src_file, 'r') as src_im, src_mf.open() as test_src_im:
            src_mask = src_im.read_masks(indexes=1, window=src_win).view('bool')
            test_mask = test_src_im.read_masks(indexes=1, window=src_win).view('bool')
            assert (test_mask[src_mask]).all()

        with rio.open(ref_file, 'r') as ref_im, ref_mf.open() as test_ref_im:
            ref_mask = ref_im.read_masks(indexes=1, window=ref_win).view('bool')
            test_mask = test_ref_im.read_masks(indexes=1, window=ref_win).view('bool')
            assert (test_mask[ref_mask]).all()


@pytest.mark.parametrize(
    'src_file, ref_file, proc_crs',
    [
        ('src_file_100cm_float', 'src_file_100cm_float', ProcCrs.ref),
        ('src_file_100cm_float', 'src_file_100cm_float', ProcCrs.src),
        ('src_file_wgs84_100cm_float', 'src_file_100cm_float', ProcCrs.ref),
        ('src_file_wgs84_100cm_float', 'src_file_100cm_float', ProcCrs.src),
        ('src_file_100cm_float', 'src_file_wgs84_100cm_float', ProcCrs.ref),
        ('src_file_100cm_float', 'src_file_wgs84_100cm_float', ProcCrs.src),
    ],
)
def test_crs(src_file: str, ref_file: str, proc_crs: ProcCrs, request: FixtureRequest):
    """Test data is not lost when reprojecting blocks with source and reference in
    different CRSs.
    """
    src_file: Path = request.getfixturevalue(src_file)
    ref_file: Path = request.getfixturevalue(ref_file)
    with RasterPairReader(src_file, ref_file, proc_crs=proc_crs) as rp:
        for block_pair in rp._block_pairs():
            src_ra, ref_ra = rp._read(block_pair)
            ref_ra_ = src_ra.reproject_like(ref_ra, resampling=Resampling.bilinear)
            assert ref_ra.array == pytest.approx(ref_ra_.array, abs=1, nan_ok=True)
            assert np.all(ref_ra_.mask()[ref_ra.mask()])
            src_ra_ = ref_ra.reproject_like(src_ra, resampling=Resampling.bilinear)
            assert src_ra.array == pytest.approx(src_ra_.array, abs=1, nan_ok=True)
            assert np.all(src_ra_.mask()[src_ra.mask()])


def test_url():
    """Test source and reference as URLs rather than files."""
    data_url = 'https://raw.githubusercontent.com/leftfield-geospatial/homonim/main/tests/data/'
    ngi_url = data_url + 'source/ngi_rgb_byte_1.tif'
    modis_url = data_url + '/reference/modis_nbar.tif'
    with RasterPairReader(ngi_url, modis_url) as rp:
        assert not rp.closed


def test_file_exists_error(ngi_src_file, landsat_ref_file):
    """Test an error is raised if a source or reference file doesn't exist."""
    for src_file, ref_file in zip(
        [ngi_src_file, 'dummy.tif'], ['dummy.tif', landsat_ref_file], strict=True
    ):
        with pytest.raises(RasterioIOError, match='No such file or directory'):
            with RasterPairReader(src_file, ref_file):
                pass
