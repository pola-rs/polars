use std::fmt;
use std::ops::Deref;

use crate::FfiSafe;
use crate::slice::FfiSlice;
use crate::vec::FfiVec;

/// A `String` that can be passed across an FFI boundary.
#[derive(Clone)]
#[repr(transparent)]
pub struct FfiString {
    bytes: FfiVec<u8>,
}

unsafe impl FfiSafe for FfiString {}

impl FfiString {
    pub fn new() -> Self {
        Self::from(String::new())
    }

    pub fn into_string(self) -> String {
        unsafe { String::from_utf8_unchecked(self.bytes.into_vec()) }
    }
}

impl From<String> for FfiString {
    fn from(string: String) -> Self {
        Self {
            bytes: FfiVec::from(string.into_bytes()),
        }
    }
}

impl Default for FfiString {
    fn default() -> Self {
        Self::new()
    }
}

impl Deref for FfiString {
    type Target = str;

    fn deref(&self) -> &str {
        unsafe { std::str::from_utf8_unchecked(&self.bytes) }
    }
}

impl fmt::Debug for FfiString {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        (**self).fmt(f)
    }
}

impl fmt::Display for FfiString {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        (**self).fmt(f)
    }
}

/// A `&'a str` that can be passed across an FFI boundary.
#[derive(Clone, Copy)]
#[repr(transparent)]
pub struct FfiStr<'a> {
    bytes: FfiSlice<'a, u8>,
}

unsafe impl FfiSafe for FfiStr<'_> {}

impl<'a> From<&'a str> for FfiStr<'a> {
    fn from(string: &'a str) -> Self {
        Self {
            bytes: FfiSlice::from(string.as_bytes()),
        }
    }
}

impl<'a> From<FfiStr<'a>> for &'a str {
    fn from(string: FfiStr<'a>) -> Self {
        unsafe { std::str::from_utf8_unchecked(<&[u8]>::from(string.bytes)) }
    }
}

impl Default for FfiStr<'_> {
    fn default() -> Self {
        Self::from("")
    }
}

impl Deref for FfiStr<'_> {
    type Target = str;

    fn deref(&self) -> &str {
        <&str>::from(*self)
    }
}

impl fmt::Debug for FfiStr<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        (**self).fmt(f)
    }
}

impl fmt::Display for FfiStr<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        (**self).fmt(f)
    }
}
