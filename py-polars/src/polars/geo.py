"""
Geospatial data types and operations, from the `polars-geo` package.

Install it with: pip install 'polars[geo]'
"""

try:
    from geopolars import *  # noqa: F403
    from geopolars import __all__  # noqa: F401
except ImportError as e:
    # an installed polars-geo that fails to load keeps its own error
    if e.name != "geopolars":
        raise
    msg = (
        "polars.geo needs the `polars-geo` package; "
        "install it with: pip install 'polars[geo]'"
    )
    raise ModuleNotFoundError(msg) from e
