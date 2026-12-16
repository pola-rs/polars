/// The keys to reserve in a hash table and in the storage next to it, from an estimated number
/// of keys. Only the storage gets a quarter more than the estimate.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TableReserve {
    pub table: usize,
    pub storage: usize,
}

impl TableReserve {
    pub fn exact(keys: usize) -> Self {
        Self {
            table: keys,
            storage: keys,
        }
    }

    pub fn for_estimate(estimated: usize) -> Self {
        Self {
            table: estimated,
            storage: estimated.saturating_mul(5) / 4,
        }
    }

    /// The reservation of one of `num_partitions` partitions that share `estimated` keys.
    pub fn per_partition(estimated: u64, num_partitions: usize) -> Self {
        let num_partitions = num_partitions.max(1) as u64;
        let per_partition =
            |keys: u64| usize::try_from(keys / num_partitions).unwrap_or(usize::MAX);
        Self {
            table: per_partition(estimated),
            storage: per_partition(estimated.saturating_mul(5) / 4),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn per_partition_keeps_padded_storage() {
        // The storage is the padded total divided, not the divided count padded.
        assert_eq!(
            TableReserve::per_partition(15, 2),
            TableReserve {
                table: 7,
                storage: 9
            }
        );
        assert_eq!(
            TableReserve::for_estimate(1_820_000),
            TableReserve {
                table: 1_820_000,
                storage: 2_275_000
            }
        );
    }
}
