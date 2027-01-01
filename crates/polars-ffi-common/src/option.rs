use crate::FfiSafe;

/// An `Option<T>` that can be passed across an FFI boundary.
#[repr(C, u8)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum FfiOption<T: FfiSafe> {
    #[default]
    None = 0,
    Some(T) = 1,
}

unsafe impl<T: FfiSafe> FfiSafe for FfiOption<T> {}

impl<T: FfiSafe> From<Option<T>> for FfiOption<T> {
    fn from(option: Option<T>) -> Self {
        match option {
            None => Self::None,
            Some(value) => Self::Some(value),
        }
    }
}

impl<T: FfiSafe> From<FfiOption<T>> for Option<T> {
    fn from(option: FfiOption<T>) -> Self {
        match option {
            FfiOption::None => None,
            FfiOption::Some(value) => Some(value),
        }
    }
}
