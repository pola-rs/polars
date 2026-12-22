use crate::FfiSafe;

/// A `Result<T>` that can be passed across an FFI boundary.
#[repr(C, u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum FfiResult<T: FfiSafe, E: FfiSafe> {
    Ok(T) = 0,
    Err(E) = 1,
}

unsafe impl<T: FfiSafe, E: FfiSafe> FfiSafe for FfiResult<T, E> {}

impl<T: FfiSafe, E: FfiSafe> From<Result<T, E>> for FfiResult<T, E> {
    fn from(result: Result<T, E>) -> Self {
        match result {
            Ok(value) => Self::Ok(value),
            Err(error) => Self::Err(error),
        }
    }
}

impl<T: FfiSafe, E: FfiSafe> From<FfiResult<T, E>> for Result<T, E> {
    fn from(result: FfiResult<T, E>) -> Self {
        match result {
            FfiResult::Ok(value) => Ok(value),
            FfiResult::Err(error) => Err(error),
        }
    }
}
