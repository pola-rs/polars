#[cfg(feature = "cse")]
use super::cse::{CanonicalIRId, CanonicalIRMap};
use super::*;
use crate::dsl::FileScanIR;
use crate::dsl::dsl_resolver::DslResolver;

// Tracks canonical source identities to check if we have duplicate sources.
#[cfg(feature = "cse")]
#[derive(Default)]
struct UniqueScans {
    ids: PlIndexSet<CanonicalIRId>,
    count: usize,
}

#[cfg(feature = "cse")]
impl UniqueScans {
    fn insert(
        &mut self,
        node: Node,
        lp_arena: &Arena<IR>,
        expr_arena: &Arena<AExpr>,
        canonical_ir_map: &mut CanonicalIRMap,
    ) {
        self.ids
            .insert(canonical_ir_map.resolve(node, lp_arena, expr_arena));
        self.count += 1;
    }
}

pub(super) struct MemberCollector {
    pub(crate) has_joins: bool,
    /// A `Union` or `HConcat`.
    pub(crate) has_unions: bool,
    /// A left, semi or anti join.
    pub(crate) has_preserving_join: bool,
    pub(crate) has_sink_multiple: bool,
    pub(crate) has_sort: bool,
    pub(crate) has_group_by: bool,
    /// A scan of a dataset that is not expanded yet.
    pub(crate) has_dataset_scan: bool,
    pub(crate) has_resolver: bool,
    pub(crate) has_recursive: bool,
    pub(crate) with_columns_count: u32,
    #[expect(clippy::disallowed_types)]
    pub(crate) seen_dsl_resolvers: Option<polars_utils::aliases::PlHashSet<Arc<DslResolver>>>,
    #[cfg(feature = "cse")]
    scans: UniqueScans,
}

impl MemberCollector {
    pub(super) fn new() -> Self {
        Self {
            has_joins: false,
            has_unions: false,
            has_preserving_join: false,
            has_sink_multiple: false,
            has_sort: false,
            has_group_by: false,
            has_dataset_scan: false,
            has_resolver: false,
            has_recursive: false,
            with_columns_count: 0,
            seen_dsl_resolvers: Some(Default::default()),
            #[cfg(feature = "cse")]
            scans: UniqueScans::default(),
        }
    }
    /// Only gives an id to the scans, which `has_duplicate_scans` needs, if `_hash_scans` is set.
    pub(super) fn collect(
        &mut self,
        root: Node,
        lp_arena: &Arena<IR>,
        _expr_arena: &Arena<AExpr>,
        _hash_scans: bool,
    ) {
        #[cfg(feature = "cse")]
        let mut canonical_ir_map = CanonicalIRMap::new();

        use IR::*;
        for (_node, alp) in lp_arena.iter(root) {
            match alp {
                SinkMultiple { .. } => self.has_sink_multiple = true,
                Join { options, .. } => {
                    self.has_joins = true;
                    self.has_preserving_join |= matches!(options.args.how, JoinType::Left)
                        || options.args.how.is_semi_anti();
                },
                Union { .. } | HConcat { .. } => self.has_unions = true,
                GroupBy { .. } => {
                    self.has_group_by = true;
                },
                Sort { .. } => {
                    self.has_sort = true;
                },
                Recursive { .. } => self.has_recursive = true,
                Scan { scan_type, .. } => {
                    self.has_dataset_scan |=
                        matches!(scan_type.as_ref(), FileScanIR::Dataset { .. });
                    #[cfg(feature = "cse")]
                    if _hash_scans {
                        self.scans
                            .insert(_node, lp_arena, _expr_arena, &mut canonical_ir_map);
                    }
                },
                HStack { .. } => {
                    self.with_columns_count += 1;
                },
                #[cfg(feature = "cse")]
                DataFrameScan { .. } if _hash_scans => {
                    self.scans
                        .insert(_node, lp_arena, _expr_arena, &mut canonical_ir_map);
                },
                #[cfg(all(feature = "cse", feature = "python"))]
                PythonScan { .. } if _hash_scans => {
                    self.scans
                        .insert(_node, lp_arena, _expr_arena, &mut canonical_ir_map);
                },
                Resolver { resolver, .. } => {
                    self.has_resolver = true;
                    self.seen_dsl_resolvers
                        .take_if(|x| !x.insert(Arc::clone(resolver)));
                },
                _ => {},
            }
        }
    }

    #[cfg(feature = "cse")]
    pub(super) fn has_duplicate_scans(&self) -> bool {
        self.scans.count != self.scans.ids.len()
    }

    pub(super) fn has_cse_equivalent_resolvers(&self) -> bool {
        self.seen_dsl_resolvers.is_none()
    }
}
