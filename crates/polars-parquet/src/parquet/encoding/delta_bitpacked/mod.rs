mod decoder;
mod encoder;

pub(crate) use decoder::Decoder;
pub(crate) use encoder::encode;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::parquet::error::ParquetResult;

    #[test]
    fn roundtrip() -> ParquetResult<()> {
        let mut multi_block = vec![1, 3, -1, 2, 3, 10, 1];
        multi_block.extend((0..256).map(|x| x - 10));
        for data in [
            vec![],
            vec![1, 3, 1, 2, 3],
            vec![1, 3, -1, 2, 3],
            vec![
                -2147483648,
                -1777158217,
                -984917788,
                -1533539476,
                -731221386,
                -1322398478,
                906736096,
            ],
            multi_block,
            vec![2, 3, 1, 2, 1],
            vec![i64::MIN, i64::MAX, i64::MIN, i64::MAX],
            vec![
                0,
                i64::MAX,
                i64::MAX - 1,
                i64::MIN + 1,
                i64::MAX,
                i64::MIN + 2,
            ],
        ] {
            let mut buffer = vec![];
            encode(data.iter().copied(), &mut buffer, 1);
            let (iter, rem) = Decoder::try_new(&buffer, None)?;
            assert_eq!(iter.collect::<Vec<_>>()?, data);
            assert!(rem?.is_empty());
        }

        Ok(())
    }
}
