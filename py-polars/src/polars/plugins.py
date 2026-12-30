from __future__ import annotations

import contextlib
import importlib.util
import sys
from functools import lru_cache
from importlib.machinery import EXTENSION_SUFFIXES
from pathlib import Path
from typing import TYPE_CHECKING, Any

from polars._utils.logging import eprint, verbose
from polars._utils.parse import parse_into_list_of_expressions
from polars._utils.wrap import wrap_expr

with contextlib.suppress(ImportError):  # Module not available when building docs
    import polars._plr as plr

if TYPE_CHECKING:
    from collections.abc import Iterable

    from polars import Expr
    from polars._typing import IntoExpr

__all__ = ["register_plugin_function"]


def register_plugin_function(
    *,
    plugin_path: Path | str,
    function_name: str,
    args: IntoExpr | Iterable[IntoExpr],
    kwargs: dict[str, Any] | None = None,
    is_elementwise: bool = False,
    changes_length: bool = False,
    returns_scalar: bool = False,
    cast_to_supertype: bool = False,
    input_wildcard_expansion: bool = False,
    pass_name_to_apply: bool = False,
    use_abs_path: bool = False,
    is_deterministic: bool = True,
) -> Expr:
    """
    Register a plugin function.

    See the `user guide <https://docs.polars.io/user-guide/plugins/expr_plugins/>`_
    for more information about plugins.

    Parameters
    ----------
    plugin_path
        Path to the plugin package. Accepts either the file path to the dynamic library
        file or the path to the directory containing it.
    function_name
        The name of the Rust function to register.
    args
        The arguments passed to this function. These get passed to the `input`
        argument on the Rust side, and have to be expressions (or be convertible
        to expressions).
    kwargs
        Non-expression arguments to the plugin function. These must be
        JSON serializable.
    is_elementwise
        Indicate that the function operates on scalars only. This will potentially
        trigger fast paths.
    changes_length
        Indicate that the function will change the length of the expression.
        For example, a `unique` or `slice` operation.
    returns_scalar
        Automatically explode on unit length if the function ran as final aggregation.
        This is the case for aggregations like `sum`, `min`, `covariance` etc.
    cast_to_supertype
        Cast the input expressions to their supertype.
    input_wildcard_expansion
        Expand wildcard expressions before executing the function.
    pass_name_to_apply
        If set to `True`, the `Series` passed to the function in a group-by operation
        will ensure the name is set. This is an extra heap allocation per group.
    use_abs_path
        If set to `True`, the path will be resolved to an absolute path.
        By default, a dynamic library inside a Python package is referred to by
        its module name, and otherwise by its path relative to the virtual
        environment.
    is_deterministic
        Indicate that the function produces the same output for the same inputs,
        allowing common subexpression and subplan elimination. Set to `False` for
        functions with randomness, observable side effects, or results that depend
        on external state.

    Returns
    -------
    Expr

    Warnings
    --------
    This is highly unsafe as this will call the C function loaded by
    `plugin::function_name`.

    The parameters you set dictate how Polars will handle the function.
    Make sure they are correct!
    """
    pyexprs = parse_into_list_of_expressions(args)
    serialized_kwargs = _serialize_kwargs(kwargs)
    lib_path, lib_module = _resolve_plugin_lib(plugin_path, use_abs_path=use_abs_path)

    return wrap_expr(
        plr.register_plugin_function(
            plugin_path=lib_path,
            plugin_module=lib_module,
            function_name=function_name,
            args=pyexprs,
            kwargs=serialized_kwargs,
            is_elementwise=is_elementwise,
            input_wildcard_expansion=input_wildcard_expansion,
            returns_scalar=returns_scalar,
            cast_to_supertype=cast_to_supertype,
            pass_name_to_apply=pass_name_to_apply,
            changes_length=changes_length,
            is_deterministic=is_deterministic,
        )
    )


def _serialize_kwargs(kwargs: dict[str, Any] | None) -> bytes:
    """Serialize the function's keyword arguments."""
    if not kwargs:
        return b""

    import pickle

    # Use the highest pickle protocol supported the serde-pickle crate:
    # https://docs.rs/serde-pickle/latest/serde_pickle/
    return pickle.dumps(kwargs, protocol=5)


@lru_cache(maxsize=16)
def _resolve_plugin_lib(
    path: Path | str, *, use_abs_path: bool = False
) -> tuple[str, str | None]:
    """
    Get the path and module name of the dynamic library to register.

    If the library is not a module inside a Python package, the module name
    is `None` and the path is relative to the virtual environment where possible.
    """
    lib_path = _find_dynamic_lib(Path(path))
    if not use_abs_path:
        if (module := _find_plugin_module(lib_path)) is not None:
            return module
        if verbose():
            eprint(
                "could not refer to plugin library by module name, "
                f"registering it by path: {lib_path}"
            )
    return str(_resolve_file_path(lib_path, use_abs_path=use_abs_path)), None


def _find_dynamic_lib(path: Path) -> Path:
    if path.is_file():
        return path

    for p in path.iterdir():
        if _is_dynamic_lib(p):
            return p

    msg = f"no dynamic library found at path: {path}"
    raise FileNotFoundError(msg)


def _find_plugin_module(lib_path: Path) -> tuple[str, str] | None:
    """Get the local path and module name of a library inside a Python package."""
    suffixes = sorted(EXTENSION_SUFFIXES, key=len, reverse=True)
    suffix = next((s for s in suffixes if lib_path.name.endswith(s)), None)
    if suffix is None:
        return None

    # The module name follows from the package folders, which contain `__init__.py`.
    directory = lib_path.parent.resolve()
    parts = [lib_path.name.removesuffix(suffix)]
    package_dir = directory
    while (package_dir / "__init__.py").is_file():
        parts.append(package_dir.name)
        package_dir = package_dir.parent
    if len(parts) == 1 or not all(p.isidentifier() for p in parts):
        return None
    name = ".".join(reversed(parts))

    try:
        origin = _find_module_file(name)
    except Exception:
        return None
    # The name must lead back to this folder, not to another copy of the package.
    if Path(origin).resolve().parent != directory:
        return None
    return origin, name


def _find_module_file(name: str) -> str:
    """
    Get the file of a plugin module.

    Called by the engine to load a plugin that was registered by module name.
    """
    spec = importlib.util.find_spec(name)
    if spec is None or spec.origin is None:
        msg = f"no module named {name!r}"
        raise ModuleNotFoundError(msg)
    return spec.origin


def _is_dynamic_lib(path: Path) -> bool:
    return path.is_file() and path.suffix in (".so", ".dll", ".pyd")


def _resolve_file_path(path: Path, *, use_abs_path: bool = False) -> Path:
    venv_path = Path(sys.prefix)

    if use_abs_path:
        return path.resolve()
    else:
        try:
            file_path = path.relative_to(venv_path)
        except ValueError:  # Fallback
            file_path = path.resolve()

    return file_path
