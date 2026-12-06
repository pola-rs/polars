//! Unreleased contract `polars.io_plugin.delta_dv.v1`: Delta deletion-vector decoding.
//!
//! The functions are pure decoders: the host reads the bytes (it owns storage and credentials),
//! and they have no state, so they may be called from any thread at any time after the plugin is
//! loaded. Corrupt vectors and ones over a resource limit fail with kind `OTHER`. It is not a
//! `PluginId` and a planning contract is a separate ID: the layout rule below makes any added
//! function pointer a new ID.
use std::ffi::{CStr, c_void};

use crate::common::{FfiBuf, FfiResult, FfiSlice};

pub const ID: &CStr = c"polars.io_plugin.delta_dv.v1";

/// A decoded deletion vector as an Arrow keep mask: packed bits, low bit first, set = keep, no
/// validity. Rows at or after `len` are kept. `bytes` is owned by the plugin's allocator and
/// released by dropping it, so the host can wrap it without copying.
#[repr(C)]
pub struct KeepMask {
    pub bytes: FfiBuf,
    pub len: u64,
}

/// The contract's entry point, pointed to by the capsule named [`ID`].
#[repr(C)]
pub struct Plugin {
    /// Decode an inline vector (portable Roaring bitmap bytes). `data.len()` must equal `size`,
    /// and the bitmap must hold `cardinality` positions, the largest below `max_rows`.
    pub decode_inline: unsafe extern "C" fn(
        data: FfiSlice<'_, u8>,
        size: u32,
        cardinality: u64,
        max_rows: u64,
    ) -> FfiResult<KeepMask>,
    /// Decode a stored vector frame (`[size: u32 BE][bitmap][crc32 BE]`, `size + 8` bytes) read
    /// from a deletion vector file at `offset`. Validates the offset (a frame follows the file's
    /// version byte), the size prefix against `expected_size`, the CRC, the bitmap, `cardinality`
    /// and `max_rows`.
    pub decode_frame: unsafe extern "C" fn(
        frame: FfiSlice<'_, u8>,
        offset: u64,
        expected_size: u32,
        cardinality: u64,
        max_rows: u64,
    ) -> FfiResult<KeepMask>,
    /// Validate the first byte of a deletion vector file (the format version).
    pub check_file_version: unsafe extern "C" fn(header: FfiSlice<'_, u8>) -> FfiResult<()>,
}

// The layout rule: a plugin's `Plugin` static is read through this layout, so any added or
// reordered function pointer needs a new ID. The pointer count is pinned here.
const _: () = {
    assert!(size_of::<Plugin>() == 3 * size_of::<*const c_void>());
};
