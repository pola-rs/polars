use serde::{Deserialize, Serialize};

use crate::{PredicateFileSkipDescription, PythonPredicateDescription, SortColumnDescription};

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct PhysicalNodeDescription {
    pub id: u64,
    pub input_ids: Vec<u64>,
    /// `id` of the [`IrNodeDescription`](crate::IrNodeDescription) whose lowering created this
    /// node. Optional only for backwards compatibility with old polars clients.
    pub ir_node_id: Option<usize>,
    pub properties: PhysicalPropsDescription,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, strum_macros::IntoStaticStr)]
#[serde(tag = "type")]
pub enum PhysicalPropsDescription {
    Default,
    CallbackSink {
        maintain_order: bool,
        chunk_size: Option<usize>,
    },
    DynamicSlice,
    FileSink {
        target: String,
        file_format: String,
        maintain_order: bool,
    },
    Filter {
        predicate: String,
    },
    Explode {
        columns: Vec<String>,
        empty_as_null: bool,
        keep_nulls: bool,
    },
    GatherEvery {
        n: usize,
        offset: usize,
    },
    GroupBy {
        num_inputs: usize,
        key_per_input: Vec<Vec<String>>,
        fused_agg_inputs_per_input: Vec<Vec<String>>,
        aggs_per_input: Vec<Vec<String>>,
    },
    DynamicGroupBy {
        index_column: String,
        period: String,
        every: String,
        offset: String,
        start_by: String,
        label: String,
        include_boundaries: bool,
        closed_window: String,
        aggs: Vec<String>,
        slice: Option<(u64, Option<usize>)>,
    },
    RollingGroupBy {
        index_column: String,
        period: String,
        offset: String,
        closed_window: String,
        slice: Option<(u64, Option<usize>)>,
        aggs: Vec<String>,
    },
    SortedGroupBy {
        key: String,
        aggs: Vec<String>,
        slice: Option<(u64, Option<usize>)>,
    },
    InMemoryMap {
        format_str: String,
    },
    Window {
        partition_by: Vec<String>,
        order_by: Vec<String>,
        exprs: Vec<String>,
        ordered_eval: bool,
        maintain_order: bool,
    },
    InMemorySink,
    Reverse,
    InMemorySource {
        n_rows: usize,
        schema_names: Vec<String>,
    },
    InputIndependentSelect {
        selectors: Vec<String>,
    },
    AsOfJoin {
        left_on: String,
        right_on: String,
        left_by: Option<Vec<String>>,
        right_by: Option<Vec<String>>,
        strategy: String,
        /// [value, dtype_str]
        tolerance: Option<[String; 2]>,
        suffix: Option<String>,
        slice: Option<(i64, Option<usize>)>,
        coalesce: String,
        allow_eq: bool,
        check_sortedness: bool,
    },
    RangeJoin {
        left_on: Vec<String>,
        right_on: Vec<String>,
        suffix: Option<String>,
        slice: Option<(i64, Option<usize>)>,
        coalesce: String,
        descending: bool,
    },
    CrossJoin {
        maintain_order: String,
        suffix: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        fused_predicate: Option<Vec<String>>,
    },
    EquiJoin {
        how: String,
        left_on: Vec<String>,
        right_on: Vec<String>,
        fused_predicate: Option<Vec<String>>,
        nulls_equal: bool,
        coalesce: String,
        maintain_order: String,
        validation: String,
        suffix: Option<String>,
    },
    MergeJoin {
        how: String,
        left_on: Vec<String>,
        right_on: Vec<String>,
        keys_row_encoded: bool,
        descending: bool,
        nulls_last: bool,
        nulls_equal: bool,
        coalesce: String,
        maintain_order: String,
        validation: String,
        suffix: Option<String>,
    },
    InMemoryJoin {
        how: String,
        left_on: Vec<String>,
        right_on: Vec<String>,
        nulls_equal: bool,
        coalesce: String,
        maintain_order: String,
        validation: String,
        suffix: Option<String>,
        slice: Option<(i64, Option<usize>)>,
    },
    InMemoryAsOfJoin {
        left_on: Vec<String>,
        right_on: Vec<String>,
        left_by: Option<Vec<String>>,
        right_by: Option<Vec<String>>,
        strategy: String,
        /// [value, dtype_str]
        tolerance: Option<[String; 2]>,
        suffix: Option<String>,
        slice: Option<(i64, Option<usize>)>,
        coalesce: String,
        allow_eq: bool,
        check_sortedness: bool,
    },
    InMemoryIEJoin {
        left_on: Vec<String>,
        right_on: Vec<String>,
        inequality_operators: Vec<InequalityOperatorDescription>,
        suffix: Option<String>,
        slice: Option<(i64, Option<usize>)>,
    },
    Map,
    MultiScan {
        scan_type: String,
        num_sources: usize,
        first_source: Option<String>,
        projected_file_columns: Vec<String>,
        row_index_name: Option<String>,
        row_index_offset: Option<u64>,
        pre_slice: Option<(i64, Option<usize>)>,
        predicate: Option<String>,
        predicate_file_skip_applied: Option<PredicateFileSkipDescription>,
        has_table_statistics: bool,
        include_file_paths: Option<String>,
        deletion_files_type: Option<String>,
        row_lineage_columns: Option<Vec<String>>,
        hive_columns: Option<Vec<String>>,
    },
    Multiplexer,
    NegativeSlice {
        offset: i64,
        length: usize,
    },
    OrderedUnion {
        num_inputs: usize,
    },
    Recursive {
        num_external_inputs: usize,
    },
    UnorderedUnion {
        num_inputs: usize,
    },
    PartitionSink {
        base_path: String,
        file_path_provider: FileProviderDescription,
        file_format: String,
        partition_strategy: String,
        partition_key_exprs: Option<Vec<String>>,
        include_keys: Option<bool>,
        maintain_order: bool,
        max_rows_per_file: u64,
        approximate_bytes_per_file: u64,
    },
    PeakMin,
    PeakMax,
    Reduce {
        exprs: Vec<String>,
    },
    Repeat,
    IntRange {
        step: i64,
        dtype: String,
    },
    Rle,
    RleId,
    Select {
        selectors: Vec<String>,
        extend_original: bool,
    },
    Shift {
        has_fill: bool,
    },
    ForwardFill {
        limit: Option<u64>,
    },
    BackwardFill {
        limit: Option<u64>,
    },
    SimpleProjection {
        columns: Vec<String>,
    },
    SinkMultiple {
        num_sinks: usize,
    },
    Sort {
        sort_columns: Vec<SortColumnDescription>,
        slice: Option<(i64, Option<usize>)>,
        multithreaded: bool,
        maintain_order: bool,
        limit: Option<u64>,
    },
    SortedUnique {
        keys: Vec<String>,
    },
    UniqueLast {
        keys: Vec<String>,
        slice: Option<(i64, Option<usize>)>,
    },
    IsFirstDistinct {
        keys: Vec<String>,
    },
    Slice {
        offset: usize,
        length: Option<usize>,
    },
    TopK {
        by_exprs: Vec<String>,
        reverse: Vec<bool>,
        nulls_last: Vec<bool>,
        dyn_pred: Option<String>,
    },
    WithRowIndex {
        name: String,
        offset: Option<u64>,
    },
    Zip {
        num_inputs: usize,
        zip_behavior: String,
    },
    CumAgg {
        kind: String,
    },
    Ewm {
        variant: String,
        alpha: f64,
        adjust: bool,
        bias: bool,
        min_samples: usize,
        ignore_nulls: bool,
    },
    SemiAntiJoin {
        left_on: Vec<String>,
        right_on: Vec<String>,
        nulls_equal: bool,
        output_as_bool: bool,
    },
    MergeSorted {
        maintain_order: bool,
    },
    PythonScan {
        scan_source_type: String,
        n_rows: Option<usize>,
        projection: Option<Vec<String>>,
        predicate: PythonPredicateDescription,
        schema_names: Vec<String>,
        is_pure: bool,
        validate_schema: bool,
        explain_name: Option<String>,
        explain_detail: Option<String>,
    },
    StrptimeInfer {
        format: Option<String>,
        strict: bool,
        exact: bool,
    },
    Interpolate {
        method: String,
    },
    Gather {
        null_on_oob: bool,
    },
    ColumnarFunction {
        num_inputs: usize,
        name: Option<String>,
    },
    RollingFixedWindowFunction {
        name: String,
        offset: i64,
        length: u64,
    },
    IsSorted {
        descending: Option<bool>,
        nulls_last: Option<bool>,
        output_name: String,
    },

    #[default]
    #[serde(other)]
    Other,
}

#[derive(Debug, Clone, Serialize, Deserialize, strum_macros::IntoStaticStr)]
pub enum FileProviderDescription {
    Hive { extension: String },
    Function,
    Iceberg,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, strum_macros::IntoStaticStr)]
pub enum InequalityOperatorDescription {
    Lt,
    LtEq,
    Gt,
    GtEq,
}
