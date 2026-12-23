"""Build from docs/ so MyST-NB reads the original GitHub notebooks in place."""

import os
from importlib.metadata import version as package_version

from docutils import nodes

project = "PUNCC"
author = "PUNCC contributors"
copyright = "2022, IRT Antoine de Saint Exupéry — DEEL"
release = package_version("puncc")
version = ".".join(release.split(".")[:2])

extensions = [
    "myst_nb",
    "sphinx_design",
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.doctest",
    "sphinx.ext.napoleon",
    "sphinx.ext.intersphinx",
    "sphinx.ext.mathjax",
    "sphinx.ext.githubpages",
    "sphinxcontrib.bibtex",
]
exclude_patterns = ["build", "**/.ipynb_checkpoints", ".ipynb_checkpoints", "_build"]
myst_enable_extensions = ["colon_fence", "dollarmath", "amsmath"]
myst_heading_anchors = 4
# Render saved outputs. Some tutorials download datasets or need a separate backend.
nb_execution_mode = "off"
bibtex_bibfiles = ["source/refs.bib"]
autodoc_member_order = "bysource"
autodoc_typehints = "signature"
autoclass_content = "both"
python_use_unqualified_type_names = True
toc_object_entries_show_parents = "hide"

# These type variables have no standalone API entry. Keep references to
# concrete PUNCC classes strict, including those in generated signatures.
nitpick_ignore = [
    ("py:class", name)
    for name in (
        "deel.puncc.core.CRC.TPrediction",
        "deel.puncc.core.CRC.TConformalPrediction",
        "deel.puncc.core.conformal.TPrediction",
        "deel.puncc.core.conformal.TSet",
        "deel.puncc.od.split._BoxOutput",
        # External annotations when building without inventories.
        "collections.abc.Callable",
        "collections.abc.Iterable",
        "collections.abc.Iterator",
        "collections.abc.Mapping",
        "collections.abc.Sequence",
        "pathlib.Path",
        "numpy.ndarray",
        "matplotlib.axes.Axes",
        "matplotlib.axes._axes.Axes",
        "PIL.Image.Image",
    )
]

# Keep local builds offline; fetch external inventories only on request.
if os.environ.get("PUNCC_INTERSPHINX") == "1":
    intersphinx_mapping = {
        "python": ("https://docs.python.org/3/", None),
        "numpy": ("https://numpy.org/doc/stable/", None),
        "sklearn": ("https://scikit-learn.org/stable/", None),
        "torch": ("https://docs.pytorch.org/docs/stable/", None),
    }

html_theme = "sphinx_rtd_theme"
html_title = "PUNCC"
html_static_path = ["_static"]
html_css_files = ["puncc.css"]
html_theme_options = {
    "collapse_navigation": False,
    "titles_only": False,
    # Sphinx counts the API page itself plus four levels below it:
    # Predictors by task → task → algorithm → method.
    "navigation_depth": 5,
    "style_nav_header_background": "#166860",
}
html_show_sourcelink = True
html_sourcelink_suffix = ""
linkcheck_retries = 2
linkcheck_timeout = 15
# COCO uses client-side routes, not HTML element IDs. Still check the page.
linkcheck_anchors_ignore_for_url = [r"https://cocodataset\.org/"]


def _predictor_shortcuts(app, doctree):
    """Group the main workflow methods under each predictor in the sidebar."""
    env = app.env
    if not env.docname.startswith("api_"):
        return

    toc = env.tocs[env.docname]
    # Use the generated anchors so each class only lists methods it documents.
    # Skip intervening section headings, attributes and helper classes.
    links = {link["anchorname"]: link for link in toc.findall(nodes.reference)}
    algorithms = nodes.bullet_list()
    for anchor, link in links.items():
        if f"{anchor}.predict" not in links:
            continue
        methods = nodes.bullet_list()
        for name in ("fit", "calibrate", "predict", "update"):
            method = links.get(f"{anchor}.{name}")
            if method is not None:
                methods += nodes.list_item("", method.parent.deepcopy())
        algorithms += nodes.list_item("", link.parent.deepcopy(), methods)
    if algorithms:
        toc[0][-1] = algorithms


def setup(app):
    # Run after Sphinx has collected each page's table of contents.
    app.connect("doctree-read", _predictor_shortcuts, priority=800)
