use super::*;

#[test]
#[cfg(all(feature = "trigonometry", feature = "dtype-struct"))]
fn arctan2_struct_column_errors() {
    let inner = df!("a" => [1i64]).unwrap();
    let s = inner.into_struct("s".into()).into_series();
    let df = df!("n" => [1i64]).unwrap().hstack(&[s.into()]).unwrap();

    for (y, x) in [("n", "s"), ("s", "n")] {
        let lazy = df.clone().lazy().select([col(y).arctan2(col(x))]);
        let schema_err = lazy.clone().collect_schema().unwrap_err();
        assert!(
            schema_err.to_string().contains("arctan2"),
            "expected arctan2 schema error for y={y}, x={x}, got: {schema_err}"
        );

        let collect_err = lazy.collect().unwrap_err();
        assert!(
            collect_err.to_string().contains("arctan2"),
            "expected arctan2 error for y={y}, x={x}, got: {collect_err}"
        );
    }
}
