//! Host side of the Delta deletion-vector plugin (`polars_delta`), see `polars_io_ext_ffi`.
//!
//! The Python layer obtains the plugin's capsule and calls [`_delta_plugin_register_decoder`],
//! which registers the decoder with the scan engine. The engine does all I/O itself; only
//! decoding crosses the plugin boundary. Dispatch is by exact capsule name.
use std::ffi::CStr;
use std::ptr::NonNull;
use std::sync::Arc;

use polars::prelude::deletion::{
    DeltaDeletionVectorDecoder, set_delta_deletion_vector_decoder,
    set_delta_deletion_vector_decoder_loader,
};
use polars_arrow::bitmap::Bitmap;
use polars_buffer::SharedStorage;
use polars_error::{PolarsError, PolarsResult, polars_bail, polars_err};
use polars_io_ext_ffi::common::{FfiError, FfiSlice};
use polars_io_ext_ffi::delta_v1;
use pyo3::prelude::*;
use pyo3::types::{PyCapsule, PyCapsuleMethods};

use crate::error::PyPolarsErr;

/// Delta plugin IDs this Polars can call, oldest first. Removing an ID drops support for
/// plugins that only provide it.
pub const SUPPORTED_IDS: &[&CStr] = &[delta_v1::ID];

/// Python distribution name of the plugin, for error messages.
const PLUGIN_NAME: &str = "polars_delta";

/// The plugin's contract struct, valid while its capsule lives.
struct PluginRef {
    plugin: NonNull<delta_v1::Plugin>,
    /// Keeps the struct valid, per the contract: Polars holds the capsule while it uses the
    /// pointer.
    _capsule: Py<PyCapsule>,
}

// SAFETY: The struct is immutable, only read through `&`, and lives as long as `_capsule`, a
// `Py` that may be sent and shared across threads. The functions it points to are stateless and
// callable from any thread (see `polars_io_ext_ffi::delta_v1`).
unsafe impl Send for PluginRef {}
unsafe impl Sync for PluginRef {}

fn dispatch(capsule: &Bound<'_, PyCapsule>) -> PolarsResult<PluginRef> {
    // SAFETY: Plugin capsule names are static; the name is only used during this call.
    let name = capsule
        .name()
        .map_err(|e| polars_err!(ComputeError: "invalid {PLUGIN_NAME} capsule: {e}"))?
        .map(|n| unsafe { n.as_cstr() }.to_owned());

    match name.as_deref() {
        Some(id) if id == delta_v1::ID => {
            let ptr = capsule
                .pointer_checked(Some(id))
                .map_err(|e| polars_err!(ComputeError: "invalid {PLUGIN_NAME} capsule: {e}"))?;
            Ok(PluginRef {
                plugin: ptr.cast(),
                _capsule: capsule.clone().unbind(),
            })
        },
        _ => polars_bail!(
            ComputeError:
            "unsupported {PLUGIN_NAME} plugin ID {}; this Polars supports {:?}",
            name.map_or_else(|| "<none>".to_owned(), |n| format!("{:?}", n.to_string_lossy())),
            SUPPORTED_IDS.iter().map(|id| id.to_str().unwrap()).collect::<Vec<_>>()
        ),
    }
}

/// Serves deletion-vector decoding from the plugin's vtable.
struct PluginDecoder(PluginRef);

impl PluginDecoder {
    fn plugin(&self) -> &delta_v1::Plugin {
        // SAFETY: A capsule named `delta_v1::ID` points to a `delta_v1::Plugin` that stays valid
        // while the capsule lives, which `PluginRef` keeps alive.
        unsafe { self.0.plugin.as_ref() }
    }
}

fn keep_mask_to_bitmap(mask: delta_v1::KeepMask) -> PolarsResult<Bitmap> {
    let len = usize::try_from(mask.len)
        .ok()
        .filter(|len| len.div_ceil(8) <= mask.bytes.len())
        .ok_or_else(|| polars_err!(ComputeError: "{PLUGIN_NAME}: invalid keep mask length"))?;
    // The buffer stays owned by the plugin's allocator (released through its callback when the
    // bitmap's last reference drops): no copy. The plugin module is never unloaded.
    let storage = SharedStorage::from_owner(mask.bytes);
    // SAFETY: `len` bits fit in the storage, checked above.
    Ok(unsafe { Bitmap::from_inner_unchecked(storage, 0, len, None) })
}

fn decode_err(e: FfiError) -> PolarsError {
    polars_err!(ComputeError: "{}", e.message())
}

impl DeltaDeletionVectorDecoder for PluginDecoder {
    fn decode_inline(
        &self,
        data: &[u8],
        size: u32,
        cardinality: u64,
        max_rows: usize,
        max_bytes: usize,
    ) -> PolarsResult<Bitmap> {
        let mask = unsafe {
            (self.plugin().decode_inline)(
                FfiSlice::new(data),
                size,
                cardinality,
                max_rows as u64,
                max_bytes as u64,
            )
        }
        .into_result()
        .map_err(decode_err)?;
        keep_mask_to_bitmap(mask)
    }

    fn decode_frame(
        &self,
        frame: &[u8],
        expected_size: u32,
        cardinality: u64,
        max_rows: usize,
        max_bytes: usize,
    ) -> PolarsResult<Bitmap> {
        let mask = unsafe {
            (self.plugin().decode_frame)(
                FfiSlice::new(frame),
                expected_size,
                cardinality,
                max_rows as u64,
                max_bytes as u64,
            )
        }
        .into_result()
        .map_err(decode_err)?;
        keep_mask_to_bitmap(mask)
    }
}

/// Register the plugin's deletion-vector decoder with the scan engine.
#[pyfunction]
pub fn _delta_plugin_register_decoder(capsule: &Bound<'_, PyAny>) -> PyResult<()> {
    let capsule = capsule.cast::<PyCapsule>()?;
    let plugin = dispatch(capsule).map_err(PyPolarsErr::from)?;
    set_delta_deletion_vector_decoder(Arc::new(PluginDecoder(plugin)));
    Ok(())
}

/// Whether a deletion-vector decoder is registered.
#[pyfunction]
pub fn _delta_plugin_decoder_registered() -> bool {
    polars::prelude::deletion::delta_deletion_vector_decoder().is_some()
}

/// Let the scan engine load the decoder on demand: a plan deserialized in another process
/// reads deletion vectors without a scan having registered the plugin first.
pub fn install_decoder_loader() {
    set_delta_deletion_vector_decoder_loader(|| {
        let reason = Python::attach(|py| {
            py.import("polars.io.delta._plugin")?
                .call_method0("dv_decoder_load_error")?
                .extract::<Option<String>>()
        })
        .map_err(|e| polars_err!(ComputeError: "cannot load the {PLUGIN_NAME} decoder: {e}"))?;
        match reason {
            None => Ok(()),
            Some(reason) => polars_bail!(
                ComputeError:
                "reading Delta deletion vectors natively requires the `polars-delta` package, \
                which cannot be used: {reason}"
            ),
        }
    });
}
