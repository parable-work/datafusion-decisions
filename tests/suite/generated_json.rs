use datafusion_decisions::{DecisionQuestion, DecisionRequest};
use serde_json::{json, Value};

fn evidence() -> Value {
    json!({
        "nested": [
            {"$serde_json::private::Number": "1"},
            {"$serde_json::private::RawValue": "true"},
            {"$serde_json::private::Number": "not a number", "other": 2},
            {"$serde_json::private::RawValue": "not JSON", "other": null},
            null,
            "",
            {},
            []
        ],
        "precise": "12345678901234567890.123456789012345678901234567890".parse::<serde_json::Number>().unwrap()
    })
}

#[test]
fn decision_types_preserve_generic_json_from_text_and_values() {
    let expected = evidence();
    let question = json!({
        "type": "extract_number",
        "instructions": expected,
        "criteria": expected,
        "extra_payload": expected,
    });
    for decoded in [
        serde_json::from_str::<DecisionQuestion>(&question.to_string()).unwrap(),
        serde_json::from_value::<DecisionQuestion>(question.clone()).unwrap(),
    ] {
        assert_eq!(decoded.instructions, Some(expected.clone()));
        assert_eq!(decoded.criteria, Some(expected.clone()));
        assert_eq!(decoded.extra.get("extra_payload"), Some(&expected));
    }
    let request =
        json!({"input":expected, "questions":{"q":question}, "model":"controlled-fixture"});
    for decoded in [
        serde_json::from_str::<DecisionRequest>(&request.to_string()).unwrap(),
        serde_json::from_value::<DecisionRequest>(request).unwrap(),
    ] {
        assert_eq!(decoded.input, expected);
        assert_eq!(decoded.questions["q"].instructions, Some(expected.clone()));
        assert_eq!(decoded.questions["q"].criteria, Some(expected.clone()));
    }
}

#[test]
fn decision_json_presence_and_null_semantics() {
    for input in [
        r#"{"type":"noul","instructions":null}"#,
        r#"{"type":"noul","instructions":null,"criteria":null}"#,
        r#"{"type":"noul"}"#,
    ] {
        let value: DecisionQuestion = serde_json::from_str(input).unwrap();
        assert!(value.instructions.is_none() || value.instructions == Some(Value::Null));
        assert!(value.criteria.is_none());
    }
    assert!(serde_json::from_str::<DecisionQuestion>(r#"{"type":""}"#).is_err());
    assert!(serde_json::from_str::<DecisionRequest>(r#"{"questions":{},"model":"test"}"#).is_err());
    let request: DecisionRequest =
        serde_json::from_str(r#"{"input":null,"questions":{},"model":"test"}"#).unwrap();
    assert!(request.input.is_null());
    assert!(request.questions.is_empty());
}
