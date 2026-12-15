use polars_utils::format_pl_smallstr;

use super::*;
use crate::series::coalesce_columns;

pub fn _join_suffix_name(name: &str, suffix: &str) -> PlSmallStr {
    format_pl_smallstr!("{name}{suffix}")
}

/// Renames the columns on the right to not clash with the left using a specified or otherwise default suffix
/// and then merges the right dataframe into the left
#[doc(hidden)]
pub fn _finish_join(
    df_left: DataFrame,
    df_right: DataFrame,
    suffix: Option<PlSmallStr>,
) -> PolarsResult<DataFrame> {
    let rsuffix = suffix
        .as_deref()
        .filter(|s| !s.is_empty())
        .or(Some("_right"));
    let rsuffix = match &suffix {
        Some(s) if s.is_empty() => None,
        Some(s) => Some(s.as_str()),
        None => rsuffix,
    };
    _finish_join_with_suffixes(df_left, df_right, None, rsuffix)
}

#[doc(hidden)]
pub fn _finish_join_with_suffixes(
    mut df_left: DataFrame,
    mut df_right: DataFrame,
    lsuffix: Option<&str>,
    rsuffix: Option<&str>,
) -> PolarsResult<DataFrame> {
    let left_names: PlHashSet<PlSmallStr> = df_left.schema().iter_names().cloned().collect();
    let right_names: PlHashSet<PlSmallStr> = df_right.schema().iter_names().cloned().collect();

    if let Some(ls) = lsuffix.filter(|s| !s.is_empty()) {
        let rename_left: Vec<_> = df_left
            .schema()
            .iter_names()
            .filter(|name| right_names.contains(*name))
            .cloned()
            .collect();
        df_left = df_left.rename_many(
            rename_left
                .iter()
                .map(|name| (name.as_str(), _join_suffix_name(name.as_str(), ls))),
        )?;
    }

    if let Some(rs) = rsuffix.filter(|s| !s.is_empty()) {
        let rename_right: Vec<_> = df_right
            .schema()
            .iter_names()
            .filter(|name| left_names.contains(*name))
            .cloned()
            .collect();
        df_right = df_right.rename_many(
            rename_right
                .iter()
                .map(|name| (name.as_str(), _join_suffix_name(name.as_str(), rs))),
        )?;
    }

    df_left.hstack_mut(df_right.columns())?;
    Ok(df_left)
}

pub fn _coalesce_full_join(
    df: DataFrame,
    keys_left: &[PlSmallStr],
    keys_right: &[PlSmallStr],
    suffix: Option<PlSmallStr>,
    df_left: &DataFrame,
) -> DataFrame {
    let rsuffix = match &suffix {
        Some(s) if s.is_empty() => None,
        Some(s) => Some(s.as_str()),
        None => Some("_right"),
    };
    _coalesce_full_join_with_suffixes(df, keys_left, keys_right, None, rsuffix, df_left)
}

pub fn _coalesce_full_join_with_suffixes(
    mut df: DataFrame,
    keys_left: &[PlSmallStr],
    keys_right: &[PlSmallStr],
    lsuffix: Option<&str>,
    rsuffix: Option<&str>,
    df_left: &DataFrame,
) -> DataFrame {
    let schema_left = if keys_left == keys_right {
        Arc::new(Schema::default())
    } else {
        df_left.schema().clone()
    };

    let schema = df.schema().clone();
    let mut to_remove = Vec::with_capacity(keys_right.len());

    let columns = unsafe { df.columns_mut() };
    for (l, r) in keys_left.iter().zip(keys_right.iter()) {
        let l_col = if l == r
            && let Some(ls) = lsuffix.filter(|s| !s.is_empty())
        {
            _join_suffix_name(l.as_str(), ls)
        } else {
            l.clone()
        };
        let pos_l = schema.get_full(l_col.as_str()).unwrap().0;

        let r_col = if (l == r || schema_left.contains(r.as_str()))
            && let Some(rs) = rsuffix.filter(|s| !s.is_empty())
        {
            _join_suffix_name(r.as_str(), rs)
        } else {
            r.clone()
        };
        let pos_r = schema.get_full(r_col.as_str()).unwrap().0;

        let left_col = columns[pos_l].clone();
        let right_col = columns[pos_r].clone();

        columns[pos_l] = coalesce_columns(&[left_col, right_col]).unwrap();
        if l_col != *l {
            columns[pos_l].rename(l.clone());
        }
        to_remove.push(pos_r);
    }
    // sort in reverse order, so the indexes remain correct if we remove.
    to_remove.sort_by(|a, b| b.cmp(a));
    for pos in to_remove {
        let _ = columns.remove(pos);
    }

    df
}

#[cfg(feature = "chunked_ids")]
pub(crate) fn create_chunked_index_mapping(chunks: &[ArrayRef], len: usize) -> Vec<ChunkId> {
    let mut vals = Vec::with_capacity(len);

    for (chunk_i, chunk) in chunks.iter().enumerate() {
        vals.extend(
            (0..chunk.len()).map(|array_i| ChunkId::store(chunk_i as IdxSize, array_i as IdxSize)),
        )
    }

    vals
}
