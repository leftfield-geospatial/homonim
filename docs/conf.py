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

# -- Project information -----------------------------------------------------
from homonim.version import __version__

project = 'Homonim'
copyright = 'Leftfield Geospatial'
author = 'Leftfield Geospatial'
release = __version__

# -- General configuration ---------------------------------------------------
extensions = [
    'sphinx.ext.intersphinx',
    'sphinx.ext.autodoc',
    'sphinx.ext.autosectionlabel',
    'sphinx_click',
    'sphinx_copybutton',
    'nbsphinx',
]

# -- Options for source files ------------------------------------------------
exclude_patterns = [
    '_build',
    '**.ipynb_checkpoints',
    'tutorials/classification.ipynb',
    'tutorials/comparison.ipynb',
]

# -- Options for HTML output -------------------------------------------------
html_theme = 'furo'
html_title = f'Homonim {__version__}'

html_theme_options = {
    # copied from https://github.com/pradyunsg/furo/blob/main/docs/conf.py
    'footer_icons': [
        {
            'name': 'GitHub',
            'url': 'https://github.com/leftfield-geospatial/homonim',
            'html': """
                <svg stroke="currentColor" fill="currentColor" stroke-width="0" viewBox="0 0 16 16">
                    <path fill-rule="evenodd" d="M8 0C3.58 0 0 3.58 0 8c0 3.54 2.29 6.53 5.47 7.59.4.07.55-.17.55-.38 0-.19-.01-.82-.01-1.49-2.01.37-2.53-.49-2.69-.94-.09-.23-.48-.94-.82-1.13-.28-.15-.68-.52-.01-.53.63-.01 1.08.58 1.23.82.72 1.21 1.87.87 2.33.66.07-.52.28-.87.51-1.07-1.78-.2-3.64-.89-3.64-3.95 0-.87.31-1.59.82-2.15-.08-.2-.36-1.02.08-2.12 0 0 .67-.21 2.2.82.64-.18 1.32-.27 2-.27.68 0 1.36.09 2 .27 1.53-1.04 2.2-.82 2.2-.82.44 1.1.16 1.92.08 2.12.51.56.82 1.27.82 2.15 0 3.07-1.87 3.75-3.65 3.95.29.25.54.73.54 1.48 0 1.07-.01 1.93-.01 2.2 0 .21.15.46.55.38A8.013 8.013 0 0 0 16 8c0-4.42-3.58-8-8-8z"></path>
                </svg>
            """,  # noqa: E501
            'class': '',
        }
    ],
    'source_repository': 'https://github.com/leftfield-geospatial/homonim/',
    'source_branch': 'main',
    'source_directory': 'docs/',
}

# -- Options for intersphinx -------------------------------------------------
intersphinx_mapping = {
    'python': ('https://docs.python.org/3', None),
    'rasterio': ('https://rasterio.readthedocs.io/en/stable/', None),
}

# -- Options for autodoc -----------------------------------------------------
autoclass_content = 'init'
autodoc_member_order = 'groupwise'
autodoc_typehints = 'description'

# -- Options for nbsphinx ----------------------------------------------------
nbsphinx_prolog = """
.. note::

   This page was generated from a Jupyter notebook. To run and interact with it, 
   you can download it :download:`here <../{{ env.docname }}.ipynb>`.
"""
# disable widget display
nbsphinx_requirejs_path = ''
nbsphinx_widgets_path = ''

# hide prompts
nbsphinx_input_prompt = '%.0s'
nbsphinx_prompt_width = '0'

# -- Options for autosectionlabel --------------------------------------------
autosectionlabel_prefix_document = True
autosectionlabel_maxdepth = 4  # avoid duplicate section labels for CLI examples

# -- Options for linkcheck ----------------------------------------------------
linkcheck_ignore = ['https://www.researchgate.net/*', 'https://gis.stackexchange.com/*']
