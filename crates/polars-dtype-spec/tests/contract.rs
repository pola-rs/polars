use polars_core::prelude::{DataType, Field};
use polars_dtype_spec::{DiagnosticKind, Operand, Operation, resolve};

#[test]
fn native_caller_matches_the_python_contract_cases() {
    use DataType::*;
    use Operand::{IntLiteral, Typed};

    let check = |op, args: &[Operand], expected| assert_eq!(resolve(op, args).unwrap(), expected);
    check(
        Operation::ConcatArray,
        &[Typed(Null), Typed(Null)],
        Array(Box::new(Null), 2),
    );
    check(
        Operation::ArrayDot,
        &[
            Typed(Array(Box::new(Int8), 2)),
            Typed(Array(Box::new(Int16), 2)),
        ],
        Int64,
    );
    check(
        Operation::ListToArray { width: 2 },
        &[Typed(List(Box::new(Float32)))],
        Array(Box::new(Float32), 2),
    );
    check(
        Operation::Covariance,
        &[Typed(Float32), Typed(Float64)],
        Float64,
    );
    check(
        Operation::TrueDivide,
        &[Typed(Float32), IntLiteral(2)],
        Float32,
    );
    check(
        Operation::ConcatList,
        &[Typed(UInt8), IntLiteral(700)],
        List(Box::new(UInt16)),
    );
    check(
        Operation::ListContains,
        &[Typed(List(Box::new(UInt8))), Typed(Int64)],
        Boolean,
    );

    let list = List(Box::new(Int16));
    let record = Struct(vec![Field::new("x".into(), list.clone())]);
    check(Operation::Field("x".into()), &[Typed(record)], list);
    let nested = |a| {
        List(Box::new(Struct(vec![
            Field::new("a".into(), a),
            Field::new("b".into(), Int32),
        ])))
    };
    check(
        Operation::Cast {
            target: nested(Int64),
            strict: true,
        },
        &[Typed(nested(Int16))],
        nested(Int64),
    );
}

#[test]
fn pass_the_actual_widened_result_to_list_to_array() {
    use DataType::*;
    use Operand::Typed;
    let intermediate = resolve(Operation::ConcatList, &[Typed(Int64), Typed(UInt64)]).unwrap();
    assert_eq!(intermediate, List(Box::new(Int128)));
    assert_eq!(
        resolve(Operation::ListToArray { width: 2 }, &[Typed(intermediate)]).unwrap(),
        Array(Box::new(Int128), 2)
    );
}

#[test]
fn distinguish_unknown_null_malformed_metadata_and_rejection() {
    use DataType::*;
    use Operand::Typed;

    let nested = |dt| List(Box::new(Struct(vec![Field::new("a".into(), dt)])));
    let cases = [
        (
            Operation::ConcatArray,
            vec![Typed(Int8), Typed(nested(Unknown(Default::default())))],
            DiagnosticKind::Unsupported,
            "operand[1].element.field[\"a\"]: unresolved dtype",
        ),
        (
            Operation::Cast {
                target: nested(Decimal(2, 3)),
                strict: false,
            },
            vec![Typed(Null)],
            DiagnosticKind::Malformed,
            "target.element.field[\"a\"]: invalid decimal precision or scale",
        ),
        (
            Operation::ConcatArray,
            vec![Typed(nested(Struct(vec![
                Field::new("v".into(), Int32),
                Field::new("v".into(), Int16),
            ])))],
            DiagnosticKind::Malformed,
            "operand[0].element.field[\"a\"].field[\"v\"]: duplicate struct field",
        ),
        (
            Operation::Covariance,
            vec![Typed(Unknown(Default::default()))],
            DiagnosticKind::Malformed,
            "wrong number of operands",
        ),
        (
            Operation::Cast {
                target: nested(Struct(vec![Field::new("b".into(), Null)])),
                strict: true,
            },
            vec![Typed(nested(Struct(vec![])))],
            DiagnosticKind::Invalid,
            "target.element.field[\"a\"]: strict cast requires the same ordered fields",
        ),
    ];
    for (op, operands, kind, message) in cases {
        let err = resolve(op, &operands).unwrap_err();
        assert_eq!(err.kind, kind);
        assert_eq!(err.to_string(), message);
    }
    assert_eq!(
        resolve(
            Operation::ListToArray { width: 0 },
            &[Typed(List(Box::new(Null)))]
        )
        .unwrap(),
        Array(Box::new(Null), 0)
    );
}
