//! Host side of the Delta deletion-vector plugin (`polars_delta`), see `polars_io_ext_ffi`.
//!
//! The Python layer obtains the plugin's capsule and calls [`_delta_plugin_register_decoder`],
//! which registers the decoder with the scan engine. The engine does all I/O itself; only
//! decoding crosses the plugin boundary. Dispatch is by exact capsule name.
use std::ffi::CStr;
use std::sync::Arc;

use polars::prelude::deletion::{DeltaDeletionVectorDecoder, set_delta_deletion_vector_decoder};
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

fn dispatch(capsule: &Bound<'_, PyCapsule>) -> PolarsResult<&'static delta_v1::Plugin> {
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
            // SAFETY: A capsule with this name points to a static `delta_v1::Plugin`, and plugin
            // extension modules are never unloaded.
            Ok(unsafe { &*(ptr.as_ptr() as *const delta_v1::Plugin) })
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
struct PluginDecoder(&'static delta_v1::Plugin);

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
    ) -> PolarsResult<Bitmap> {
        let mask = unsafe {
            (self.0.decode_inline)(FfiSlice::new(data), size, cardinality, max_rows as u64)
        }
        .into_result()
        .map_err(decode_err)?;
        keep_mask_to_bitmap(mask)
    }

    fn decode_frame(
        &self,
        frame: &[u8],
        offset: u64,
        expected_size: u32,
        cardinality: u64,
        max_rows: usize,
    ) -> PolarsResult<Bitmap> {
        let mask = unsafe {
            (self.0.decode_frame)(
                FfiSlice::new(frame),
                offset,
                expected_size,
                cardinality,
                max_rows as u64,
            )
        }
        .into_result()
        .map_err(decode_err)?;
        keep_mask_to_bitmap(mask)
    }

    fn check_file_version(&self, header: &[u8]) -> PolarsResult<()> {
        unsafe { (self.0.check_file_version)(FfiSlice::new(header)) }
            .into_result()
            .map_err(decode_err)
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
