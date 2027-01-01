//! Interface with cloud storage through the object_store crate.

#[cfg(feature = "aws-config")]
mod aws_native;
#[cfg(feature = "aws")]
mod aws_profile;
#[cfg(feature = "aws")]
mod aws_signer;
#[cfg(feature = "cloud")]
mod glob;
#[cfg(feature = "cloud")]
mod object_store_setup;
pub mod options;
#[cfg(feature = "cloud")]
mod polars_object_store;

#[cfg(feature = "aws")]
pub use aws_signer::AwsSigner;
#[cfg(feature = "cloud")]
pub use glob::*;
#[cfg(feature = "cloud")]
pub use object_store_setup::*;
pub use options::*;
#[cfg(feature = "cloud")]
pub use polars_object_store::*;

#[cfg(feature = "cloud")]
pub mod cloud_writer;
#[cfg(feature = "cloud")]
pub mod concurrency;
pub mod concurrency_config;
#[cfg(feature = "cloud")]
pub mod credential_provider;

#[cfg(feature = "cloud")]
pub mod dns;
#[cfg(feature = "http")]
mod http_origin_store;
#[cfg(feature = "cloud")]
pub mod http_rate_limit;
#[cfg(feature = "cloud")]
mod stall_timer;
#[cfg(feature = "cloud")]
pub mod token_bucket;
#[cfg(feature = "cloud")]
pub mod vended;
