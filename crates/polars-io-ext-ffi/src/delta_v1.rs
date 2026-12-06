//! Unreleased contract `polars.io_plugin.delta_dv.v1`: Delta deletion-vector decoding.
//!
//! The functions are pure decoders: the host reads the bytes (it owns storage and credentials)
//! and checks what is not part of a vector's bytes (a vector file's version byte and the offset of
//! a frame in it), and they have no state, so they may be called from any thread at any time after
//! the plugin is loaded. The host sets the resource limits: `max_rows` bounds the keep mask and
//! `max_bytes` the serialized vector. Corrupt vectors and ones over a limit fail with kind
//! `OTHER`. It is not a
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
    /// Decode an inline vector (portable Roaring bitmap bytes). `data.len()` must equal `size` and
    /// not exceed `max_bytes`, and the bitmap must hold `cardinality` positions, the largest
    /// below `max_rows`.
    pub decode_inline: unsafe extern "C" fn(
        data: FfiSlice<'_, u8>,
        size: u32,
        cardinality: u64,
        max_rows: u64,
        max_bytes: u64,
    ) -> FfiResult<KeepMask>,
    /// Decode a stored vector frame (`[size: u32 BE][bitmap][crc32 BE]`, `size + 8` bytes) read
    /// from a deletion vector file. Validates the size prefix against `expected_size`, the CRC,
    /// the bitmap, `cardinality`, `max_rows` and `max_bytes` (on the bitmap).
    pub decode_frame: unsafe extern "C" fn(
        frame: FfiSlice<'_, u8>,
        expected_size: u32,
        cardinality: u64,
        max_rows: u64,
        max_bytes: u64,
    ) -> FfiResult<KeepMask>,
}

// The layout rule: a plugin's `Plugin` static is read through this layout, so any added or
// reordered function pointer needs a new ID. The pointer count is pinned here.
const _: () = {
    assert!(size_of::<Plugin>() == 2 * size_of::<*const c_void>());
};
