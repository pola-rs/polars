use crate::morsel::{Morsel, MorselLinearizer};
use crate::nodes::io_sources::multi_scan::components::apply_extra_ops::InlineColumns;
use crate::nodes::io_sources::multi_scan::reader_interface::output::{
    FileReaderOutputRecv, RecvError,
};

#[derive(Copy, Clone)]
pub enum BridgeState {
    NotYetStarted,
    Running,
    Stopped(StopReason),
}

#[derive(Copy, Clone)]
pub enum StopReason {
    /// Disconnected from the reader side. The reader pipeline handle should be joined on in this case to
    /// determine if the readers disconnected due to an error.
    ReadersDisconnected,
    /// Disconnected from the multi scan ComputeNode.
    ComputeNodeDisconnected,
}

/// Port for the reader side.
///
/// Note: `first_morsel` is a residual from post-op initialization.
pub enum BridgeRecvPort {
    Direct {
        rx: FileReaderOutputRecv,
        first_morsel: Option<Morsel>,
        /// Applied to each received morsel.
        columns: Option<InlineColumns>,
    },
    /// Parallel post-apply ops will connect through this.
    Linearized { rx: MorselLinearizer },
    /// One port shared across files: unordered scans send morsels in arrival order, the ordered
    /// pool in file order.
    Merged {
        rx: tokio::sync::mpsc::Receiver<Morsel>,
    },
}

impl BridgeRecvPort {
    pub async fn recv(&mut self) -> Result<Morsel, RecvError> {
        use BridgeRecvPort::*;
        match self {
            Direct {
                rx,
                first_morsel,
                columns,
            } => {
                // Kept here until its columns are applied, so a dropped `recv` loses nothing.
                if first_morsel.is_none() {
                    *first_morsel = Some(rx.recv().await?);
                }
                let morsel = first_morsel.as_mut().unwrap();
                if let Some(columns) = columns {
                    let mut df = morsel.df_mut().await;
                    columns.apply(&mut df);
                }
                Ok(first_morsel.take().unwrap())
            },
            Linearized { rx } => rx.get().await.ok_or(RecvError),
            Merged { rx } => rx.recv().await.ok_or(RecvError),
        }
    }
}
