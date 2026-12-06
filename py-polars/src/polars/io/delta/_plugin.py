"""The `polars-delta` deletion-vector decoder and the versioned I/O plugin handshake."""

from __future__ import annotations

import importlib
import warnings
from typing import Any

from polars.exceptions import ComputeError

_NOT_INSTALLED = "it is not installed"
_UNSUPPORTED_BUILD = "this Polars build cannot use a deletion vector decoder plugin"
_warned = False


class IncompatiblePluginError(ComputeError):
    """The installed `polars_delta` shares no I/O plugin contract with this Polars."""


def _plugin_capsule(supported_ids: list[str]) -> Any:
    plugin = importlib.import_module("polars_delta")
    shared = set(supported_ids).intersection(plugin._polars_io_plugin_ids)
    if not shared:
        msg = "polars_delta has no compatible Delta I/O plugin contract; upgrade polars and polars-delta"
        raise IncompatiblePluginError(msg)
    return plugin._capsule(max(shared, key=lambda s: int(s.rsplit(".v", 1)[1])))


def dv_decoder_supported_build() -> bool:
    """Whether this Polars build can use a deletion-vector decoder plugin at all."""
    import polars._plr as plr

    return hasattr(plr, "_delta_plugin_register_decoder")


def dv_decoder_load_error() -> str | None:
    """
    Register the `polars-delta` deletion-vector decoder; the reason if it cannot be.

    Not installed, incompatible with this Polars, or failing to load all mean
    unavailable, never an exception.
    """
    import polars._plr as plr

    if not dv_decoder_supported_build():
        return _UNSUPPORTED_BUILD
    try:
        if not plr._delta_plugin_decoder_registered():
            plr._delta_plugin_register_decoder(_plugin_capsule(plr._IO_PLUGIN_IDS))
    except ModuleNotFoundError as e:
        if e.name == "polars_delta":
            return _NOT_INSTALLED
        return f"failed to load: {e}"
    except IncompatiblePluginError:
        return "the installed version is incompatible with this version of Polars, upgrade it"
    except Exception as e:
        return f"failed to load: {e}"
    return None


def dv_decoder_available() -> bool:
    """
    Whether the `polars-delta` plugin's deletion-vector decoder is registered.

    Registers it if the plugin is installed and compatible. A plugin that is not
    installed means unavailable silently; one that is installed but cannot be used
    warns once per process, with the reason.
    """
    global _warned
    reason = dv_decoder_load_error()
    if reason is None:
        return True
    if reason not in (_NOT_INSTALLED, _UNSUPPORTED_BUILD) and not _warned:
        _warned = True
        msg = (
            "not reading Delta deletion vectors with the `polars-delta` package, "
            f"which cannot be used: {reason}"
        )
        warnings.warn(msg, UserWarning, stacklevel=2)
    return False
