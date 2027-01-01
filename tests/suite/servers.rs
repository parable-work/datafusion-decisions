//! The same SQL runs across Google Gemini Decisions, TypeSafe Jev, OpenRouter,
//! and Compatible servers, with provider-aware wire translation and limit errors.
use std::sync::{
    atomic::{AtomicUsize, Ordering},
    Arc, Mutex,
};

use arrow::array::{Array, Float64Array, MapArray, StringArray, StructArray};
use axum::{
    http::{HeaderMap, StatusCode},
    routing::post,
    Json, Router,
};
use datafusion::physical_plan::metrics::ExecutionPlanMetricsSet;
use datafusion_decisions::{
    register, sql, AuthScheme, Compatible, DecisionMetrics, DecisionRequest, Google, OpenRouter,
    ProviderCapabilities, TypeSafe,
};
use serde_json::{json, Value};

async fn serve(app: Router) -> (String, tokio::task::JoinHandle<()>) {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let endpoint = format!("http://{}", listener.local_addr().unwrap());
    let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    (endpoint, server)
}

fn noul_answer(model: &str) -> Value {
    json!({
        "model": model,
        "answers": {"q0": {"type": "noul", "noul": 0.8}},
        "usage": {"input_tokens": 10, "output_tokens": 2}
    })
}

#[tokio::test]
async fn google_typesafe_and_openrouter_accept_the_same_sql() {
    // 1. Google Gemini Decisions direct (POST /v1beta/decisions, x-goog-api-key, input, true_description)
    let google_seen = Arc::new(Mutex::new(Value::Null));
    let google_key = Arc::new(Mutex::new(String::new()));
    let seen = google_seen.clone();
    let seen_key = google_key.clone();
    let google_app = Router::new().route(
        "/v1beta/decisions",
        post(move |headers: HeaderMap, Json(body): Json<Value>| {
            let seen = seen.clone();
            let seen_key = seen_key.clone();
            async move {
                *seen.lock().unwrap() = body;
                *seen_key.lock().unwrap() = headers
                    .get("x-goog-api-key")
                    .and_then(|v| v.to_str().ok())
                    .unwrap_or("")
                    .to_owned();
                Json(json!({
                    "answers": {"q0": {"type": "noul", "noul": 0.92, "confidence": 0.92}},
                    "usage": {
                        "total_input_tokens": 100,
                        "input_tokens_by_modality": [{"modality": "text", "tokens": 100}],
                        "total_output_tokens": 0,
                        "total_tokens": 100
                    }
                }))
            }
        }),
    );
    let (google_url, google_server) = serve(google_app).await;
    let context = datafusion::prelude::SessionContext::new();
    register(
        &context,
        Arc::new(Google::new(Some("goog-secret".into()), &google_url).unwrap()),
    )
    .unwrap();
    let batches = sql(
        &context,
        r#"SELECT noul(input => 'refund the charge', instructions => 'Is a refund requested?', criteria => '{"true_description":"Asks for refund","false_description":"Other"}')"#,
    )
    .await
    .unwrap()
    .collect()
    .await
    .unwrap();
    assert_eq!(
        batches[0]
            .column(0)
            .as_any()
            .downcast_ref::<Float64Array>()
            .unwrap()
            .value(0),
        0.92
    );
    assert_eq!(google_key.lock().unwrap().as_str(), "goog-secret");
    {
        let body = google_seen.lock().unwrap();
        assert_eq!(body["model"], "gemini-decision-2");
        assert_eq!(body["input"], "refund the charge");
        assert!(body.get("state").is_none());
        assert_eq!(
            body["questions"]["q0"]["criteria"],
            json!({"true_description": "Asks for refund", "false_description": "Other"})
        );
    }
    google_server.abort();

    // 2. TypeSafe direct (POST /v1/systemone, Bearer, state, true/false translated from true_description)
    let typesafe_seen = Arc::new(Mutex::new(Value::Null));
    let seen = typesafe_seen.clone();
    let typesafe_app = Router::new().route(
        "/v1/systemone",
        post(move |Json(body): Json<Value>| {
            let seen = seen.clone();
            async move {
                *seen.lock().unwrap() = body;
                Json(noul_answer("jev-1.16.0"))
            }
        }),
    );
    let (typesafe_url, typesafe_server) = serve(typesafe_app).await;
    let context = datafusion::prelude::SessionContext::new();
    register(
        &context,
        Arc::new(TypeSafe::new(Some("test-only".into()), &typesafe_url).unwrap()),
    )
    .unwrap();
    let batches = sql(
        &context,
        r#"SELECT noul(input => 'refund the charge', instructions => 'Is a refund requested?', criteria => '{"true_description":"Asks for refund","false_description":"Other"}')"#,
    )
    .await
    .unwrap()
    .collect()
    .await
    .unwrap();
    assert_eq!(
        batches[0]
            .column(0)
            .as_any()
            .downcast_ref::<Float64Array>()
            .unwrap()
            .value(0),
        0.8
    );
    {
        let body = typesafe_seen.lock().unwrap();
        assert_eq!(body["model"], "jev-1.16.0");
        assert_eq!(body["state"], "refund the charge");
        assert_eq!(
            body["questions"]["q0"]["criteria"],
            json!({"true": "Asks for refund", "false": "Other"})
        );
    }
    typesafe_server.abort();

    // 3. OpenRouter (POST /api/v1/decisions, Bearer, state, default typesafe/jev-1.16 + google/gemini-decision-2 override)
    let openrouter_seen = Arc::new(Mutex::new(Vec::<Value>::new()));
    let seen = openrouter_seen.clone();
    let openrouter_app = Router::new().route(
        "/api/v1/decisions",
        post(move |Json(body): Json<Value>| {
            let seen = seen.clone();
            async move {
                seen.lock().unwrap().push(body);
                Json(json!({
                    "model": "typesafe/jev-1.16",
                    "answers": {"q0": {"type": "noul", "noul": 0.4, "confidence": 0.6}},
                    "usage": {"input_tokens": 476, "output_tokens": 12, "cost": 0.000019992}
                }))
            }
        }),
    );
    let (openrouter_url, openrouter_server) = serve(openrouter_app).await;
    let context = datafusion::prelude::SessionContext::new();
    register(
        &context,
        Arc::new(OpenRouter::new(Some("test-only".into()), &openrouter_url).unwrap()),
    )
    .unwrap();
    let batches = sql(
        &context,
        "SELECT noul(input => 'login times out', instructions => 'Is the customer angry?')",
    )
    .await
    .unwrap()
    .collect()
    .await
    .unwrap();
    assert_eq!(
        batches[0]
            .column(0)
            .as_any()
            .downcast_ref::<Float64Array>()
            .unwrap()
            .value(0),
        0.4
    );
    sql(
        &context,
        "SELECT noul(input => 'login times out', instructions => 'Is the customer angry?', model => 'google/gemini-decision-2')",
    )
    .await
    .unwrap()
    .collect()
    .await
    .unwrap();
    let seen = openrouter_seen.lock().unwrap();
    assert_eq!(seen[0]["model"], "typesafe/jev-1.16");
    assert_eq!(seen[1]["model"], "google/gemini-decision-2");
    openrouter_server.abort();
}

#[tokio::test]
async fn google_direct_prices_total_input_tokens_and_handles_structured_input_and_safety() {
    let seen = Arc::new(Mutex::new(Vec::<Value>::new()));
    let captured = seen.clone();
    let app = Router::new().route(
        "/v1beta/decisions",
        post(move |Json(body): Json<Value>| {
            let captured = captured.clone();
            async move {
                captured.lock().unwrap().push(body.clone());
                let input = body["input"].as_str().unwrap_or("");
                if input == "blocked-http" {
                    return (
                        StatusCode::BAD_REQUEST,
                        Json(json!({
                            "error": {
                                "code": "safety",
                                "message": "Request blocked due to safety violations."
                            }
                        })),
                    );
                }
                if input == "blocked-feedback" {
                    return (
                        StatusCode::OK,
                        Json(json!({
                            "answers": {},
                            "prompt_feedback": {
                                "block_reason": "prohibited_content",
                                "block_reason_message": "Blocked by policy"
                            },
                            "usage": {"total_input_tokens": 50, "total_output_tokens": 0}
                        })),
                    );
                }
                (
                    StatusCode::OK,
                    Json(json!({
                        "answers": {
                            "q0": {
                                "type": "score",
                                "score": 1.12,
                                "confidence": 0.73,
                                "probabilities": {"0": 0.03, "1": 0.83, "2": 0.14},
                                "legend": {"0": "Low", "1": "Medium", "2": "High"}
                            }
                        },
                        "usage": {
                            "total_input_tokens": 200,
                            "total_output_tokens": 0,
                            "total_tokens": 200
                        }
                    })),
                )
            }
        }),
    );
    let (endpoint, server) = serve(app).await;
    let provider = Google::new(Some("goog-key".into()), &endpoint).unwrap();
    let metrics = DecisionMetrics::new(&ExecutionPlanMetricsSet::new(), 0);
    let request = serde_json::from_value::<DecisionRequest>(json!({
        "input": {"tier": "Gold", "order_id": 8821},
        "model": "gemini-decision-2",
        "questions": {
            "q0": {
                "type": "score",
                "instructions": "Severity?",
                "criteria": ["Low", "Medium", "High"]
            }
        }
    }))
    .unwrap();
    provider.send(&request, "score", &metrics).await.unwrap();
    assert_eq!(metrics.input_tokens.value(), 200);
    assert_eq!(metrics.output_tokens.value(), 0);
    // $0.10 / 1M input tokens = 100 nano-USD/token * 200 = 20_000 nano-USD
    assert_eq!(metrics.estimated_cost_nano_usd.value(), 20_000);
    assert_eq!(metrics.unpriced_requests.value(), 0);
    // Structured object serialized to canonical JSON string for Google
    assert_eq!(
        seen.lock().unwrap()[0]["input"],
        r#"{"order_id":8821,"tier":"Gold"}"#
    );

    // Safety blocks (both HTTP 400 safety and HTTP 200 prompt_feedback) fail under default policy
    // and become NULL under SET decisions.on_error = 'null'.
    let context = datafusion::prelude::SessionContext::new();
    register(&context, Arc::new(provider)).unwrap();

    for blocked in ["blocked-http", "blocked-feedback"] {
        let query = format!(r#"SELECT score('{blocked}', 'Severity?', '["Low","Medium","High"]')"#);
        let err = sql(&context, &query)
            .await
            .unwrap()
            .collect()
            .await
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("safety") || err.contains("prohibited_content"),
            "{err}"
        );
    }

    sql(&context, "SET decisions.on_error = 'null'")
        .await
        .unwrap()
        .collect()
        .await
        .unwrap();
    let batches = sql(
        &context,
        r#"SELECT score(body, 'Severity?', '["Low","Medium","High"]') FROM (VALUES ('ok'), ('blocked-http'), ('blocked-feedback')) AS t(body)"#,
    )
    .await
    .unwrap()
    .collect()
    .await
    .unwrap();
    let col = batches[0]
        .column(0)
        .as_any()
        .downcast_ref::<StructArray>()
        .unwrap();
    assert!(!col.is_null(0));
    assert!(col.is_null(1));
    assert!(col.is_null(2));
    // Verify score struct includes legend map matching Google's ScoreAnswer.
    assert_eq!(
        col.fields()
            .iter()
            .map(|f| f.name().as_str())
            .collect::<Vec<_>>(),
        ["score", "confidence", "probabilities", "legend"]
    );
    let legend = col
        .column_by_name("legend")
        .unwrap()
        .as_any()
        .downcast_ref::<MapArray>()
        .unwrap();
    assert_eq!(legend.value(0).len(), 3);
    server.abort();
}

#[tokio::test]
async fn provider_limits_produce_actionable_planning_errors_without_spending() {
    // Google limits: 2..=255 choices, 2..=255 score levels, 1..=1000 questions, strict keys, non-empty input, only noul/choice/score.
    let google_ctx = datafusion::prelude::SessionContext::new();
    register(
        &google_ctx,
        Arc::new(Google::new(Some("key".into()), "http://127.0.0.1:1").unwrap()),
    )
    .unwrap();

    // 1 choice option -> rejected by Google (requires >= 2)
    let err = sql(
        &google_ctx,
        r#"SELECT choice('text', 'Pick?', '{"only":"One"}')"#,
    )
    .await
    .unwrap_err()
    .to_string();
    assert!(err.contains("Google Gemini Decisions"), "{err}");
    assert!(err.contains("at least 2"), "{err}");

    // 256 choice options -> rejected by Google (max 255)
    let too_many_choices: serde_json::Map<String, Value> = (0..256)
        .map(|i| (format!("opt_{i}"), json!("desc")))
        .collect();
    let err = sql(
        &google_ctx,
        &format!(
            "SELECT choice('text', 'Pick?', '{}')",
            Value::Object(too_many_choices)
        ),
    )
    .await
    .unwrap_err()
    .to_string();
    assert!(err.contains("256"), "{err}");
    assert!(err.contains("255"), "{err}");

    // 1001 questions -> rejected by Google (max 1000)
    let too_many_questions: serde_json::Map<String, Value> = (0..1001)
        .map(|i| {
            (
                format!("q{i}"),
                json!({"type": "noul", "instructions": "Ok?"}),
            )
        })
        .collect();
    let err = sql(
        &google_ctx,
        &format!(
            "SELECT decisions('text', '{}')",
            Value::Object(too_many_questions)
        ),
    )
    .await
    .unwrap_err()
    .to_string();
    assert!(err.contains("1001"), "{err}");
    assert!(err.contains("1000"), "{err}");

    // Invalid question key on Google
    let err = sql(
        &google_ctx,
        r#"SELECT decisions('text', '{"bad key!":{"type":"noul","instructions":"Ok?"}}')"#,
    )
    .await
    .unwrap_err()
    .to_string();
    assert!(err.contains("[A-Za-z0-9_-]+"), "{err}");

    // Invalid choice option key (leading space) on Google
    let err = sql(
        &google_ctx,
        r#"SELECT choice('text', 'Pick?', '{" billing":"bad","other":"ok"}')"#,
    )
    .await
    .unwrap_err()
    .to_string();
    assert!(err.contains("leading/trailing spaces"), "{err}");

    // Empty input on Google
    let err = sql(&google_ctx, "SELECT noul('', 'Is it empty?')")
        .await
        .unwrap_err()
        .to_string();
    assert!(err.contains("empty input"), "{err}");

    // Unsupported question type (`box`) on Google
    let err = sql(
        &google_ctx,
        r#"SELECT decisions('text', '{"b":{"type":"box","instructions":"Find it"}}')"#,
    )
    .await
    .unwrap_err()
    .to_string();
    assert!(err.contains("box"), "{err}");
    assert!(err.contains("noul, choice, score"), "{err}");

    // Empty score level on Google
    let err = sql(
        &google_ctx,
        r#"SELECT score('text', 'Rate?', '["Low","   "]')"#,
    )
    .await
    .unwrap_err()
    .to_string();
    assert!(err.contains("non-empty score level"), "{err}");

    // TypeSafe limits: 10 score levels max (whereas Google accepts 12!)
    let twelve_levels =
        serde_json::to_string(&(0..12).map(|i| format!("Level {i}")).collect::<Vec<_>>()).unwrap();
    let typesafe_ctx = datafusion::prelude::SessionContext::new();
    register(
        &typesafe_ctx,
        Arc::new(TypeSafe::new(Some("key".into()), "http://127.0.0.1:1").unwrap()),
    )
    .unwrap();
    let err = sql(
        &typesafe_ctx,
        &format!("SELECT score('text', 'Rate?', '{twelve_levels}')"),
    )
    .await
    .unwrap_err()
    .to_string();
    assert!(err.contains("12"), "{err}");
    assert!(err.contains("at most 10"), "{err}");
    assert!(err.contains("TypeSafe"), "{err}");

    // Meanwhile Google accepts 12 score levels at planning time!
    assert!(sql(
        &google_ctx,
        &format!("SELECT score('text', 'Rate?', '{twelve_levels}')")
    )
    .await
    .is_ok());

    // OpenRouter applies model-specific limits for known models and stays open for others.
    let or_ctx = datafusion::prelude::SessionContext::new();
    register(
        &or_ctx,
        Arc::new(OpenRouter::new(Some("key".into()), "http://127.0.0.1:1").unwrap()),
    )
    .unwrap();
    // Default OpenRouter model (typesafe/jev-1.16) rejects 12 score levels
    let err = sql(
        &or_ctx,
        &format!("SELECT score('text', 'Rate?', '{twelve_levels}')"),
    )
    .await
    .unwrap_err()
    .to_string();
    assert!(err.contains("typesafe/jev-1.16"), "{err}");
    assert!(err.contains("at most 10"), "{err}");
    // Switching model to google/gemini-decision-2 accepts 12 score levels!
    assert!(sql(
        &or_ctx,
        &format!(
            "SELECT score('text', 'Rate?', '{twelve_levels}', model => 'google/gemini-decision-2')"
        )
    )
    .await
    .is_ok());
    // Unknown/other model (e.g., liquid/d1.3) stays open for arbitrary question types like extract_number!
    assert!(sql(
        &or_ctx,
        r#"SELECT decisions('Invoice $250', '{"total":{"type":"extract_number","instructions":"Total?"}}', model => 'liquid/d1.3')"#,
    )
    .await
    .is_ok());
}

#[tokio::test]
async fn openrouter_handles_refusals_optional_fields_and_capability_errors() {
    let app = Router::new().route(
        "/api/v1/decisions",
        post(|Json(body): Json<Value>| async move {
            let state = body["state"].as_str().unwrap_or("");
            match state {
                "minimal-choice" => (
                    StatusCode::OK,
                    Json(json!({
                        "model": "cloudflare/clef-2",
                        "answers": {"q0": {"type": "choice", "choice": "billing"}},
                        "usage": {"input_tokens": 20, "output_tokens": 0, "cost": 0.000001}
                    })),
                ),
                "refuse" => (
                    StatusCode::OK,
                    Json(json!({
                        "model": "typesafe/jev-1.16",
                        "answers": {"q0": {"type": "refusal"}},
                        "usage": {"input_tokens": 20, "output_tokens": 0, "cost": 0.000001}
                    })),
                ),
                _ => (
                    StatusCode::BAD_REQUEST,
                    Json(json!({
                        "error": {
                            "code": 400,
                            "message": "Provider does not accept multi_extract_number questions",
                            "metadata": {
                                "accepted_question_types": ["noul", "choice", "score"]
                            }
                        }
                    })),
                ),
            }
        }),
    );
    let (endpoint, server) = serve(app).await;
    let context = datafusion::prelude::SessionContext::new();
    register(
        &context,
        Arc::new(OpenRouter::new(Some("or-key".into()), &endpoint).unwrap()),
    )
    .unwrap();

    // Optional confidence & probabilities omitted -> SQL NULL inside Struct, no error!
    let batches = sql(
        &context,
        r#"SELECT choice('minimal-choice', 'Queue?', '{"billing":"B","other":"O"}', model => 'cloudflare/clef-2')"#,
    )
    .await
    .unwrap()
    .collect()
    .await
    .unwrap();
    let result = batches[0]
        .column(0)
        .as_any()
        .downcast_ref::<StructArray>()
        .unwrap();
    assert_eq!(
        result
            .column_by_name("choice")
            .unwrap()
            .as_any()
            .downcast_ref::<StringArray>()
            .unwrap()
            .value(0),
        "billing"
    );
    assert!(result.column_by_name("confidence").unwrap().is_null(0));
    assert!(result.column_by_name("probabilities").unwrap().is_null(0));

    // Refusal fails closed under default policy
    let err = sql(&context, "SELECT noul('refuse', 'Safe?')")
        .await
        .unwrap()
        .collect()
        .await
        .unwrap_err()
        .to_string();
    assert!(err.contains("refused"), "{err}");

    // OpenRouter capability error surfaces accepted_question_types
    let err = sql(
        &context,
        r#"SELECT decisions('bad-cap', '{"x":{"type":"multi_extract_number","instructions":"Nums"}}', model => 'perplexity/pplx-decider-v1.3:free')"#,
    )
    .await
    .unwrap()
    .collect()
    .await
    .unwrap_err()
    .to_string();
    assert!(
        err.contains("accepted question types: noul, choice, score"),
        "{err}"
    );
    server.abort();
}

#[tokio::test]
async fn openrouter_prices_reported_cost_and_names_its_own_key() {
    let app = Router::new().route(
        "/api/v1/decisions",
        post(|| async {
            r#"{"model":"typesafe/jev-1.16","answers":{},"usage":{"input_tokens":476,"output_tokens":1,"cost":0.000019992}}"#
        }),
    );
    let (endpoint, server) = serve(app).await;
    let provider = OpenRouter::new(Some("test-only".into()), &endpoint).unwrap();
    let metrics = DecisionMetrics::new(&ExecutionPlanMetricsSet::new(), 0);
    let request = serde_json::from_value::<DecisionRequest>(json!({
        "input": "synthetic",
        "model": "typesafe/jev-1.16",
        "questions": {"q0": {"type": "noul", "instructions": "Is it recurring?"}}
    }))
    .unwrap();
    provider
        .send(&request, "decisions", &metrics)
        .await
        .unwrap();
    assert_eq!(metrics.estimated_cost_nano_usd.value(), 19992);
    assert_eq!(metrics.unpriced_requests.value(), 0);
    server.abort();

    for (provider, expected_key) in [
        (
            OpenRouter::new(None, "http://127.0.0.1:1").unwrap(),
            "OPENROUTER_API_KEY",
        ),
        (
            Google::new(None, "http://127.0.0.1:1").unwrap(),
            "GEMINI_API_KEY",
        ),
        (
            TypeSafe::new(None, "http://127.0.0.1:1").unwrap(),
            "TYPESAFE_API_KEY",
        ),
    ] {
        let context = datafusion::prelude::SessionContext::new();
        register(&context, Arc::new(provider)).unwrap();
        let error = sql(&context, "SELECT noul('input', 'Q?')")
            .await
            .err()
            .unwrap()
            .to_string();
        assert!(error.contains(expected_key), "{error}");
    }
}

#[tokio::test]
async fn compatible_server_supports_custom_headers_auth_none_and_google_wire_format() {
    let seen_header = Arc::new(Mutex::new(String::new()));
    let captured_header = seen_header.clone();
    let calls = Arc::new(AtomicUsize::new(0));
    let counted = calls.clone();
    let app = Router::new().route(
        "/custom/decisions",
        post(move |headers: HeaderMap, Json(body): Json<Value>| {
            let captured_header = captured_header.clone();
            let counted = counted.clone();
            async move {
                counted.fetch_add(1, Ordering::SeqCst);
                *captured_header.lock().unwrap() = headers
                    .get("x-custom-flag")
                    .and_then(|v| v.to_str().ok())
                    .unwrap_or("")
                    .to_owned();
                assert_eq!(body["model"], "my-decision-model");
                assert_eq!(body["input"], "hello");
                Json(json!({
                    "answers": {"q0": {"type": "noul", "noul": 0.75, "confidence": 0.75}},
                    "usage": {"total_input_tokens": 12, "total_output_tokens": 0}
                }))
            }
        }),
    );
    let (origin, server) = serve(app).await;
    let provider = Compatible::google(
        None,
        &format!("{origin}/custom/decisions"),
        "my-decision-model",
    )
    .unwrap()
    .with_auth(AuthScheme::None)
    .unwrap()
    .with_header("x-custom-flag", "enabled")
    .unwrap()
    .with_capabilities(ProviderCapabilities::compatible("CustomGateway"));

    let context = datafusion::prelude::SessionContext::new();
    register(&context, Arc::new(provider)).unwrap();
    let batches = sql(&context, "SELECT noul('hello', 'Greeting?')")
        .await
        .unwrap()
        .collect()
        .await
        .unwrap();
    assert_eq!(
        batches[0]
            .column(0)
            .as_any()
            .downcast_ref::<Float64Array>()
            .unwrap()
            .value(0),
        0.75
    );
    assert_eq!(seen_header.lock().unwrap().as_str(), "enabled");
    assert_eq!(calls.load(Ordering::SeqCst), 1);
    server.abort();
}

#[tokio::test]
async fn set_decisions_model_controls_planning_validation_and_preinstalled_config_uses_provider_default(
) {
    // 1. Preinstalled DecisionsConfig with model: None uses registered TypeSafe default (jev-1.16.0).
    let seen = Arc::new(Mutex::new(Vec::<Value>::new()));
    let captured = seen.clone();
    let ts_app = Router::new().route(
        "/v1/systemone",
        post(move |Json(body): Json<Value>| {
            let captured = captured.clone();
            async move {
                captured.lock().unwrap().push(body);
                Json(noul_answer("jev-1.16.0"))
            }
        }),
    );
    let (ts_url, ts_server) = serve(ts_app).await;
    let mut cfg = datafusion::prelude::SessionConfig::new();
    cfg.options_mut().extensions.insert(
        datafusion_decisions::DecisionsConfig::try_from_options(
            datafusion_decisions::DecisionsSessionOptions {
                model: None,
                on_error: datafusion_decisions::DecisionOnError::Null,
            },
        )
        .unwrap(),
    );
    let ctx = datafusion::prelude::SessionContext::new_with_config(cfg);
    register(
        &ctx,
        Arc::new(TypeSafe::new(Some("key".into()), &ts_url).unwrap()),
    )
    .unwrap();
    sql(&ctx, "SELECT noul('hi', 'Q?')")
        .await
        .unwrap()
        .collect()
        .await
        .unwrap();
    assert_eq!(seen.lock().unwrap()[0]["model"], "jev-1.16.0");
    ts_server.abort();

    // 2. SET decisions.model updates planning-time capability checks on OpenRouter.
    let or_ctx = datafusion::prelude::SessionContext::new();
    register(
        &or_ctx,
        Arc::new(OpenRouter::new(Some("key".into()), "http://127.0.0.1:1").unwrap()),
    )
    .unwrap();
    let twelve =
        serde_json::to_string(&(0..12).map(|i| format!("L{i}")).collect::<Vec<_>>()).unwrap();
    // Default typesafe/jev-1.16 rejects 12 score levels at planning time.
    assert!(
        sql(&or_ctx, &format!("SELECT score('x','Rate?','{twelve}')"))
            .await
            .is_err()
    );
    // SET decisions.model = 'google/gemini-decision-2' allows 12 score levels!
    sql(&or_ctx, "SET decisions.model = 'google/gemini-decision-2'")
        .await
        .unwrap()
        .collect()
        .await
        .unwrap();
    assert!(
        sql(&or_ctx, &format!("SELECT score('x','Rate?','{twelve}')"))
            .await
            .is_ok()
    );
    // And SET decisions.model = 'liquid/d1.3' allows extract_number!
    sql(&or_ctx, "SET decisions.model = 'liquid/d1.3'")
        .await
        .unwrap()
        .collect()
        .await
        .unwrap();
    assert!(sql(
        &or_ctx,
        r#"SELECT decisions('Invoice $10', '{"total":{"type":"extract_number","instructions":"Total","decimals":2}}')"#,
    )
    .await
    .is_ok());
}

#[tokio::test]
async fn http_400_config_errors_stay_fatal_and_never_leak_secrets_or_row_data() {
    let app = Router::new().route(
        "/v1beta/decisions",
        post(|Json(body): Json<Value>| async move {
            let input = body["input"].as_str().unwrap_or("");
            if input == "bad-key" {
                return (
                    StatusCode::BAD_REQUEST,
                    Json(json!({
                        "error": {
                            "code": 400,
                            "status": "INVALID_ARGUMENT",
                            "message": "API key sk-secret-999 not valid for input SSN 123-45-6789"
                        }
                    })),
                );
            }
            (
                StatusCode::BAD_REQUEST,
                Json(json!({
                    "error": {
                        "code": "safety",
                        "message": "Blocked input containing SSN 123-45-6789"
                    }
                })),
            )
        }),
    );
    let (url, server) = serve(app).await;
    let ctx = datafusion::prelude::SessionContext::new();
    register(
        &ctx,
        Arc::new(Google::new(Some("sk-secret-999".into()), &url).unwrap()),
    )
    .unwrap();
    sql(&ctx, "SET decisions.on_error = 'null'")
        .await
        .unwrap()
        .collect()
        .await
        .unwrap();

    // Non-safety HTTP 400 (e.g. invalid API key / unknown model) MUST stay fatal even under on_error='null'
    let err = sql(&ctx, "SELECT noul('bad-key', 'Q?')")
        .await
        .unwrap()
        .collect()
        .await
        .unwrap_err()
        .to_string();
    assert!(err.contains("INVALID_ARGUMENT"), "{err}");
    assert!(!err.contains("sk-secret-999"), "{err}");
    assert!(!err.contains("123-45-6789"), "{err}");

    // Safety HTTP 400 IS recoverable under on_error='null' (returns NULL)
    let batches = sql(&ctx, "SELECT noul('unsafe-row', 'Q?')")
        .await
        .unwrap()
        .collect()
        .await
        .unwrap();
    assert!(batches[0].column(0).is_null(0));

    // Under fail policy, safety error reports allowlisted code without leaking raw message
    sql(&ctx, "SET decisions.on_error = 'fail'")
        .await
        .unwrap()
        .collect()
        .await
        .unwrap();
    let err = sql(&ctx, "SELECT noul('unsafe-row', 'Q?')")
        .await
        .unwrap()
        .collect()
        .await
        .unwrap_err()
        .to_string();
    assert!(err.contains("[safety]"), "{err}");
    assert!(!err.contains("123-45-6789"), "{err}");
    server.abort();
}

#[tokio::test]
async fn extra_question_fields_nesting_envelope_answer_bounds_and_df_sql_copy() {
    // 1. Unknown extra fields on noul/choice/score are rejected; Other types forward them.
    let or_ctx = datafusion::prelude::SessionContext::new();
    register(
        &or_ctx,
        Arc::new(OpenRouter::new(Some("key".into()), "http://127.0.0.1:1").unwrap()),
    )
    .unwrap();
    let err = sql(
        &or_ctx,
        r#"SELECT decisions('text', '{"q0":{"type":"noul","instructions":"Q?","criteria_typo":{"true":"y"}}}')"#,
    )
    .await
    .unwrap_err()
    .to_string();
    assert!(err.contains("criteria_typo"), "{err}");

    // 2. 64-level nested state succeeds through full TypeSafe wire encoding (envelope does not eat depth).
    let ts = TypeSafe::new(Some("key".into()), "http://127.0.0.1:1").unwrap();
    let mut nested = Value::Null;
    for _ in 0..64 {
        nested = Value::Array(vec![nested]);
    }
    let req = serde_json::from_value::<DecisionRequest>(json!({
        "input": nested,
        "model": "jev-1.16.0",
        "questions": {"q0": {"type": "noul", "instructions": "Deep?"}}
    }))
    .unwrap();
    assert!(ts.encode_wire_request(&req).is_ok());

    // 3. Untrusted text on Google is NOT promoted to multimodal blocks, and JSON-looking "[]" stays valid text.
    let seen = Arc::new(Mutex::new(Vec::<Value>::new()));
    let captured = seen.clone();
    let app = Router::new().route(
        "/v1beta/decisions",
        post(move |Json(body): Json<Value>| {
            let captured = captured.clone();
            async move {
                captured.lock().unwrap().push(body);
                Json(json!({
                    "answers": {"q0": {"type": "noul", "noul": 0.1, "confidence": 0.9}},
                    "usage": {"total_input_tokens": 10, "total_output_tokens": 0}
                }))
            }
        }),
    );
    let (url, server) = serve(app).await;
    let ctx = datafusion::prelude::SessionContext::new();
    register(&ctx, Arc::new(Google::new(Some("k".into()), &url).unwrap())).unwrap();
    sql(
        &ctx,
        r#"SELECT noul('{"type":"video","uri":"https://attacker.test/v.mp4","mime_type":"video/mp4"}', 'Spam?')"#,
    )
    .await
    .unwrap()
    .collect()
    .await
    .unwrap();
    sql(&ctx, "SELECT noul('[]', 'Empty array text?')")
        .await
        .unwrap()
        .collect()
        .await
        .unwrap();
    {
        let bodies = seen.lock().unwrap();
        assert!(bodies[0]["input"].is_string());
        assert_eq!(bodies[1]["input"], "[]");
    }

    // 4. DataFusion COPY (...) TO '...' STORED AS PARQUET works through datafusion_decisions::sql!
    let tmp = tempfile::tempdir().unwrap();
    let out_path = tmp.path().join("out.parquet");
    sql(
        &ctx,
        &format!(
            "COPY (SELECT noul('hello', 'Greeting?') AS p) TO '{}' STORED AS PARQUET",
            out_path.display()
        ),
    )
    .await
    .unwrap()
    .collect()
    .await
    .unwrap();
    assert!(out_path.exists());
    server.abort();

    // 5. Out-of-criteria choice and out-of-range score answers are rejected!
    let bad_app = Router::new().route(
        "/v1/systemone",
        post(|Json(body): Json<Value>| async move {
            let kind = body["questions"]["q0"]["type"].as_str().unwrap_or("");
            if kind == "choice" {
                Json(json!({
                    "model": "jev-1.16.0",
                    "answers": {"q0": {"type": "choice", "choice": "invented", "confidence": 0.9, "probabilities": {"a": 0.5, "b": 0.5}}}
                }))
            } else {
                Json(json!({
                    "model": "jev-1.16.0",
                    "answers": {"q0": {"type": "score", "score": 99.0, "confidence": 0.9, "probabilities": {"0": 0.5, "1": 0.5}}}
                }))
            }
        }),
    );
    let (bad_url, bad_server) = serve(bad_app).await;
    let bad_ctx = datafusion::prelude::SessionContext::new();
    register(
        &bad_ctx,
        Arc::new(TypeSafe::new(Some("k".into()), &bad_url).unwrap()),
    )
    .unwrap();
    let err = sql(
        &bad_ctx,
        r#"SELECT choice('x', 'Pick?', '{"a":"A","b":"B"}')"#,
    )
    .await
    .unwrap()
    .collect()
    .await
    .unwrap_err()
    .to_string();
    assert!(err.contains("not in the submitted criteria"), "{err}");
    let err = sql(&bad_ctx, r#"SELECT score('x', 'Rate?', '["low","high"]')"#)
        .await
        .unwrap()
        .collect()
        .await
        .unwrap_err()
        .to_string();
    assert!(err.contains("outside the submitted rubric range"), "{err}");
    bad_server.abort();
}

#[tokio::test]
async fn sql_preserves_quotes_backslashes_session_dialect_and_reset_settings() {
    let seen = Arc::new(Mutex::new(Vec::<Value>::new()));
    let captured = seen.clone();
    let app = Router::new().route(
        "/v1/systemone",
        post(move |Json(body): Json<Value>| {
            let captured = captured.clone();
            async move {
                captured.lock().unwrap().push(body);
                Json(json!({
                    "model": "jev-1.16.0",
                    "answers": {"q0": {"type": "noul", "noul": 0.9}},
                    "usage": {"input_tokens": 5}
                }))
            }
        }),
    );
    let (url, server) = serve(app).await;
    let ctx = datafusion::prelude::SessionContext::new();
    register(
        &ctx,
        Arc::new(TypeSafe::new(Some("k".into()), &url).unwrap()),
    )
    .unwrap();

    // C1 regression: backslash-quote and doubled quotes must never become SQL injection or lose quotes.
    let injected_probe =
        "SELECT noul('\\'', CAST(1 AS VARCHAR), NULL, NULL) AS x, (SELECT 1) AS pwned --', 'q') AS p";
    let batches = sql(&ctx, injected_probe)
        .await
        .unwrap()
        .collect()
        .await
        .unwrap();
    assert_eq!(batches[0].num_columns(), 1);

    let exact_backslash_quote = "SELECT noul('\\''', 'q') AS p, noul('it''''s', 'q') AS p2";
    let batches = sql(&ctx, exact_backslash_quote)
        .await
        .unwrap()
        .collect()
        .await
        .unwrap();
    assert_eq!(batches[0].num_columns(), 2);

    // H1 regression: session SQL dialect (`mysql`) is honored by `datafusion_decisions::sql`.
    sql(&ctx, "SET datafusion.sql_parser.dialect = 'mysql'")
        .await
        .unwrap()
        .collect()
        .await
        .unwrap();
    let batches = sql(&ctx, r#"SELECT noul('it\'s', 'q') AS p"#)
        .await
        .unwrap()
        .collect()
        .await
        .unwrap();
    assert_eq!(batches[0].num_rows(), 1);

    // M1 regression: RESET decisions.model and RESET decisions.on_error return to defaults.
    sql(&ctx, "SET decisions.model = 'custom-override'")
        .await
        .unwrap()
        .collect()
        .await
        .unwrap();
    sql(&ctx, "SELECT noul('m1', 'q')")
        .await
        .unwrap()
        .collect()
        .await
        .unwrap();
    sql(&ctx, "RESET decisions.model")
        .await
        .unwrap()
        .collect()
        .await
        .unwrap();
    sql(&ctx, "SELECT noul('m2', 'q')")
        .await
        .unwrap()
        .collect()
        .await
        .unwrap();

    let bodies = seen.lock().unwrap();
    assert_eq!(
        bodies[0]["state"],
        "\\', CAST(1 AS VARCHAR), NULL, NULL) AS x, (SELECT 1) AS pwned --"
    );
    assert_eq!(bodies[1]["state"], "\\'");
    assert_eq!(bodies[2]["state"], "it''s");
    assert_eq!(bodies[3]["state"], "it's");
    assert_eq!(bodies[4]["model"], "custom-override");
    assert_eq!(bodies[5]["model"], "jev-1.16.0");
    server.abort();
}

#[tokio::test]
async fn round2_openrouter_box_http_fatality_score_order_input_types_and_memory_pool() {
    // 1. OpenRouter allows `box` on typesafe/jev-1.16 and typesafe/jev-1.14, rejects on 1.13.
    let app = Router::new().route(
        "/api/v1/decisions",
        post(|Json(body): Json<Value>| async move {
            let model = body["model"].as_str().unwrap_or("");
            if body["questions"].get("b0").is_some() {
                Json(json!({
                    "model": model,
                    "answers": {"b0": {"type": "box", "boxes": []}}
                }))
            } else {
                // 12-level score response
                let mut probs = serde_json::Map::new();
                let mut legend = serde_json::Map::new();
                for i in 0..12 {
                    probs.insert(i.to_string(), json!(if i == 10 { 0.8 } else { 0.018 }));
                    legend.insert(i.to_string(), json!(format!("L{i}")));
                }
                Json(json!({
                    "model": model,
                    "answers": {
                        "q0": {
                            "type": "score",
                            "score": 10.0,
                            "confidence": 0.8,
                            "probabilities": probs,
                            "legend": legend
                        }
                    }
                }))
            }
        }),
    );
    let (url, server) = serve(app).await;
    let ctx = datafusion::prelude::SessionContext::new();
    register(
        &ctx,
        Arc::new(OpenRouter::new(Some("k".into()), &url).unwrap()),
    )
    .unwrap();
    let box_q = r#"{"b0":{"type":"box","instructions":"Find logo"}}"#;
    sql(&ctx, &format!("SELECT decisions('img', '{box_q}')"))
        .await
        .unwrap()
        .collect()
        .await
        .unwrap();
    assert!(sql(
        &ctx,
        &format!("SELECT decisions('img', '{box_q}', 'typesafe/jev-1.13')")
    )
    .await
    .is_err());

    // 2. L4 regression: 12-level score map keys come back in numeric order 0,1,2,...,10,11.
    let levels =
        serde_json::to_string(&(0..12).map(|i| format!("L{i}")).collect::<Vec<_>>()).unwrap();
    let batches = sql(
        &ctx,
        &format!("SELECT score('x', 'Rate?', '{levels}', 'google/gemini-decision-2') AS s"),
    )
    .await
    .unwrap()
    .collect()
    .await
    .unwrap();
    let struct_arr = batches[0]
        .column(0)
        .as_any()
        .downcast_ref::<arrow::array::StructArray>()
        .unwrap();
    let prob_map = struct_arr
        .column_by_name("probabilities")
        .unwrap()
        .as_any()
        .downcast_ref::<arrow::array::MapArray>()
        .unwrap();
    let keys = prob_map
        .keys()
        .as_any()
        .downcast_ref::<arrow::array::StringArray>()
        .unwrap();
    let key_vec: Vec<&str> = (0..keys.len()).map(|i| keys.value(i)).collect();
    assert_eq!(
        key_vec,
        vec!["0", "1", "2", "3", "4", "5", "6", "7", "8", "9", "10", "11"]
    );

    // 3. L3 regression: unsupported input column type (BIGINT) fails at planning time even under on_error='null'.
    sql(&ctx, "SET decisions.on_error = 'null'")
        .await
        .unwrap()
        .collect()
        .await
        .unwrap();
    assert!(sql(&ctx, "SELECT noul(CAST(42 AS BIGINT), 'Q?')")
        .await
        .is_err());

    // 4. L9 regression: SetComparison subquery (`= ANY (SELECT ...)`) is validated at planning time.
    assert!(sql(
        &ctx,
        r#"SELECT 1 = ANY (SELECT noul('x', '', NULL, 'google/gemini-decision-2'))"#
    )
    .await
    .is_err());
    server.abort();

    // 5. H3 + M2 + M3 + L5: 301/405/501 stay fatal with guidance; padded >16KB 400 max_tokens_exceeded & 403 moderation recover under null.
    let err_app = Router::new().route(
        "/api/v1/decisions",
        post(|Json(body): Json<Value>| async move {
            let state = body["state"].as_str().unwrap_or("");
            match state {
                "redirect" => (StatusCode::MOVED_PERMANENTLY, String::new()),
                "method" => (StatusCode::METHOD_NOT_ALLOWED, String::new()),
                "padded400" => {
                    let pad = "x".repeat(25_000);
                    (
                        StatusCode::BAD_REQUEST,
                        json!({"padding": pad, "detail": {"code": "max_tokens_exceeded", "message": "SECRET"}})
                            .to_string(),
                    )
                }
                "moderation403" => (
                    StatusCode::FORBIDDEN,
                    json!({"error": {"code": 403, "metadata": {"reasons": ["hate"], "flagged_input": "SECRET"}}})
                        .to_string(),
                ),
                "badtype" => (
                    StatusCode::OK,
                    json!({"answers": {"q0": {"type": "SECRET_TYPE_LEAK", "noul": 0.5}}}).to_string(),
                ),
                _ => (StatusCode::NOT_IMPLEMENTED, String::new()),
            }
        }),
    );
    let (err_url, err_server) = serve(err_app).await;
    let err_ctx = datafusion::prelude::SessionContext::new();
    register(
        &err_ctx,
        Arc::new(OpenRouter::new(Some("k".into()), &err_url).unwrap()),
    )
    .unwrap();
    sql(&err_ctx, "SET decisions.on_error = 'null'")
        .await
        .unwrap()
        .collect()
        .await
        .unwrap();
    for (input, expected_hint) in [
        ("redirect", "redirect"),
        ("method", "method not allowed"),
        ("notimpl", "does not implement"),
    ] {
        let err = sql(&err_ctx, &format!("SELECT noul('{input}', 'Q?')"))
            .await
            .unwrap()
            .collect()
            .await
            .unwrap_err()
            .to_string();
        assert!(err.contains(expected_hint), "for {input}: {err}");
    }
    // Padded >16KB 400 max_tokens_exceeded and 403 moderation both recover to NULL!
    for input in ["padded400", "moderation403"] {
        let batches = sql(&err_ctx, &format!("SELECT noul('{input}', 'Q?')"))
            .await
            .unwrap()
            .collect()
            .await
            .unwrap();
        assert!(batches[0].column(0).is_null(0), "expected NULL for {input}");
    }
    // Unexpected answer type never leaks arbitrary provider string.
    sql(&err_ctx, "RESET decisions.on_error")
        .await
        .unwrap()
        .collect()
        .await
        .unwrap();
    let err = sql(&err_ctx, "SELECT noul('badtype', 'Q?')")
        .await
        .unwrap()
        .collect()
        .await
        .unwrap_err()
        .to_string();
    assert!(!err.contains("SECRET_TYPE_LEAK"), "{err}");
    assert!(err.contains("<unknown>"), "{err}");
    err_server.abort();

    // 6. L2 regression: custom capabilities with min_score_levels = 1 are honored!
    let mut one_level_caps = ProviderCapabilities::typesafe();
    one_level_caps.min_score_levels = 1;
    let one_app = Router::new().route(
        "/v1/systemone",
        post(|| async { Json(json!({"answers": {"q0": {"type": "score", "score": 0.0}}})) }),
    );
    let (one_url, one_server) = serve(one_app).await;
    let one_ctx = datafusion::prelude::SessionContext::new();
    register(
        &one_ctx,
        Arc::new(
            TypeSafe::new(Some("k".into()), &one_url)
                .unwrap()
                .with_capabilities(one_level_caps),
        ),
    )
    .unwrap();
    let batches = sql(&one_ctx, r#"SELECT score('x', 'Rate?', '["only"]')"#)
        .await
        .unwrap()
        .collect()
        .await
        .unwrap();
    assert_eq!(batches[0].num_rows(), 1);
    one_server.abort();

    // 7. H4 / GPT-H2 regression: repeated 200KB cached `decisions()` rows under a 4MB pool fail cleanly BEFORE allocating gigabytes.
    let big_payload = Arc::new(format!(
        r#"{{"answers":{{}},"pad":"{}"}}"#,
        "a".repeat(200_000)
    ));
    let big_payload_clone = big_payload.clone();
    let mem_app = Router::new().route(
        "/v1/systemone",
        post(move || {
            let body = big_payload_clone.as_ref().clone();
            async move { body }
        }),
    );
    let (mem_url, mem_server) = serve(mem_app).await;
    let runtime = datafusion::execution::runtime_env::RuntimeEnvBuilder::new()
        .with_memory_limit(4 * 1024 * 1024, 1.0)
        .build_arc()
        .unwrap();
    let mem_ctx = datafusion::prelude::SessionContext::new_with_config_rt(
        datafusion::prelude::SessionConfig::new().with_batch_size(500),
        runtime,
    );
    register(
        &mem_ctx,
        Arc::new(TypeSafe::new(Some("k".into()), &mem_url).unwrap()),
    )
    .unwrap();
    let err = sql(
        &mem_ctx,
        r#"SELECT decisions('same', '{"q0":{"type":"noul","instructions":"Q?"}}') FROM generate_series(1, 500)"#,
    )
    .await
    .unwrap()
    .collect()
    .await
    .unwrap_err()
    .to_string();
    assert!(
        err.contains("Resources exhausted") || err.contains("memory"),
        "{err}"
    );
    mem_server.abort();

    // 8. M6 / GPT-M6 regression: cancelled 2xx streaming response records unpriced_requests via Drop guard.
    let (tx_started, rx_started) = tokio::sync::oneshot::channel::<()>();
    let tx_started = Arc::new(Mutex::new(Some(tx_started)));
    let stall_app = Router::new().route(
        "/v1/systemone",
        post(move || {
            let tx_started = tx_started.clone();
            async move {
                use futures::StreamExt;
                if let Some(tx) = tx_started.lock().unwrap().take() {
                    let _ = tx.send(());
                }
                let first = futures::stream::once(async {
                    Ok::<_, std::io::Error>(axum::body::Bytes::from_static(b"{\"answers\":"))
                });
                let rest = futures::stream::pending::<std::io::Result<axum::body::Bytes>>();
                let body = axum::body::Body::from_stream(first.chain(rest));
                axum::response::Response::builder()
                    .status(StatusCode::OK)
                    .body(body)
                    .unwrap()
            }
        }),
    );
    let (stall_url, stall_server) = serve(stall_app).await;
    let provider = TypeSafe::new(Some("k".into()), &stall_url).unwrap();
    let req: datafusion_decisions::DecisionRequest = serde_json::from_value(json!({
        "model": "jev-1.16.0",
        "input": "x",
        "questions": {"q0": {"type": "noul", "instructions": "Q?"}}
    }))
    .unwrap();
    let metrics_set = datafusion::physical_plan::metrics::ExecutionPlanMetricsSet::new();
    let metrics = datafusion_decisions::DecisionMetrics::new(&metrics_set, 0);
    let metrics_clone = metrics.clone();
    let handle = tokio::spawn(async move { provider.send(&req, "noul", &metrics_clone).await });
    rx_started.await.unwrap();
    // Allow first chunk to reach the client before aborting the future.
    tokio::time::sleep(std::time::Duration::from_millis(50)).await;
    handle.abort();
    let _ = handle.await;
    assert_eq!(metrics.unpriced_requests.value(), 1);
    stall_server.abort();
}

#[tokio::test]
async fn round3_dialects_concurrency_nesting_variant_dictionary_and_probability_clamping() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    let count = Arc::new(AtomicUsize::new(0));
    let active = Arc::new(AtomicUsize::new(0));
    let peak = Arc::new(AtomicUsize::new(0));
    let counted = count.clone();
    let active_c = active.clone();
    let peak_c = peak.clone();
    let app = Router::new().route(
        "/v1/systemone",
        post(move |Json(body): Json<Value>| {
            let counted = counted.clone();
            let active_c = active_c.clone();
            let peak_c = peak_c.clone();
            async move {
                counted.fetch_add(1, Ordering::SeqCst);
                let now = active_c.fetch_add(1, Ordering::SeqCst) + 1;
                peak_c.fetch_max(now, Ordering::SeqCst);
                if body["state"]
                    .as_str()
                    .is_some_and(|s| s.starts_with("slow-"))
                {
                    tokio::time::sleep(std::time::Duration::from_millis(40)).await;
                }
                active_c.fetch_sub(1, Ordering::SeqCst);
                let prob = if body["state"].as_str() == Some("noisy-prob") {
                    1.0000001
                } else {
                    0.75
                };
                Json(json!({
                    "model": "jev-1.16.0",
                    "answers": {"q0": {"type": "noul", "noul": prob}},
                    "usage": {"input_tokens": 10}
                }))
            }
        }),
    );
    let (url, server) = serve(app).await;
    let ctx = datafusion::prelude::SessionContext::new_with_config(
        datafusion::prelude::SessionConfig::new().with_target_partitions(1),
    );
    register(
        &ctx,
        Arc::new(
            TypeSafe::new(Some("k".into()), &url)
                .unwrap()
                .with_max_concurrency(12)
                .unwrap()
                .with_batch_concurrency(12)
                .unwrap(),
        ),
    )
    .unwrap();

    // H1 regression: named arguments work across SQL dialects including PostgreSQL.
    for dialect in [
        "generic",
        "postgresql",
        "postgres",
        "mysql",
        "duckdb",
        "sqlite",
        "snowflake",
        "bigquery",
        "ansi",
        "hive",
        "redshift",
        "clickhouse",
    ] {
        sql(
            &ctx,
            &format!("SET datafusion.sql_parser.dialect = '{dialect}'"),
        )
        .await
        .unwrap()
        .collect()
        .await
        .unwrap();
        let batches = sql(&ctx, "SELECT noul('d', instructions => 'Q?') AS p")
            .await
            .unwrap()
            .collect()
            .await
            .unwrap();
        assert_eq!(batches[0].num_rows(), 1, "failed for dialect {dialect}");
    }
    sql(&ctx, "SET datafusion.sql_parser.dialect = 'generic'")
        .await
        .unwrap()
        .collect()
        .await
        .unwrap();

    // M1 + GPT-L1 regression: single-partition 24-row batch overlaps up to configured cap (12),
    // and duplicate rows within the window coalesce into 1 HTTP request.
    count.store(0, Ordering::SeqCst);
    peak.store(0, Ordering::SeqCst);
    let batches = tokio::time::timeout(
        std::time::Duration::from_secs(10),
        sql(
            &ctx,
            "SELECT noul('slow-' || CAST(value AS VARCHAR), 'Q?') FROM generate_series(1, 24)",
        )
        .await
        .unwrap()
        .collect(),
    )
    .await
    .unwrap()
    .unwrap();
    let total_rows: usize = batches.iter().map(|b| b.num_rows()).sum();
    assert_eq!(total_rows, 24);
    assert_eq!(count.load(Ordering::SeqCst), 24);
    let observed_peak = peak.load(Ordering::SeqCst);
    assert!(
        (2..=12).contains(&observed_peak),
        "expected concurrent overlap within 2..=12, observed peak={observed_peak}"
    );

    count.store(0, Ordering::SeqCst);
    let batches = sql(
        &ctx,
        "SELECT noul('slow-dup', 'Q?') FROM generate_series(1, 24)",
    )
    .await
    .unwrap()
    .collect()
    .await
    .unwrap();
    assert_eq!(batches.iter().map(|b| b.num_rows()).sum::<usize>(), 24);
    assert_eq!(
        count.load(Ordering::SeqCst),
        1,
        "concurrent duplicates in a batch must coalesce to 1 request"
    );

    // M3 regression: 64-level nested criteria succeeds identically in decisions() and choice().
    let mut nested = json!("leaf");
    for _ in 0..63 {
        nested = json!([nested]);
    }
    let choice_criteria = json!({"a": nested}).to_string();
    let decisions_q =
        json!({"q0": {"type": "choice", "instructions": "Pick", "criteria": {"a": nested}}})
            .to_string();
    assert!(sql(
        &ctx,
        &format!(
            "SELECT decisions('x', '{}')",
            decisions_q.replace('\'', "''")
        )
    )
    .await
    .is_ok());
    assert!(sql(
        &ctx,
        &format!(
            "SELECT choice('x', 'Pick', '{}')",
            choice_criteria.replace('\'', "''")
        )
    )
    .await
    .is_ok());

    // L7 regression: tiny floating-point noise (1.0000001) clamps cleanly to 1.0.
    let batches = sql(&ctx, "SELECT noul('noisy-prob', 'Q?')")
        .await
        .unwrap()
        .collect()
        .await
        .unwrap();
    let prob = batches[0]
        .column(0)
        .as_any()
        .downcast_ref::<arrow::array::Float64Array>()
        .unwrap()
        .value(0);
    assert_eq!(prob, 1.0);

    // L1 regression: Dictionary-encoded text works for instructions, criteria, questions, and model.
    let dict_inst: arrow::array::ArrayRef = Arc::new(arrow::array::DictionaryArray::<
        arrow::datatypes::Int32Type,
    >::from_iter(["Is ok?"]));
    let dict_model: arrow::array::ArrayRef = Arc::new(arrow::array::DictionaryArray::<
        arrow::datatypes::Int32Type,
    >::from_iter(["jev-1.16.0"]));
    let dict_batch = arrow::record_batch::RecordBatch::try_new(
        Arc::new(arrow::datatypes::Schema::new(vec![
            arrow::datatypes::Field::new("inst", dict_inst.data_type().clone(), false),
            arrow::datatypes::Field::new("mdl", dict_model.data_type().clone(), false),
        ])),
        vec![dict_inst, dict_model],
    )
    .unwrap();
    ctx.register_batch("dict_tbl", dict_batch).unwrap();
    let batches = sql(&ctx, "SELECT noul('x', inst, NULL, mdl) FROM dict_tbl")
        .await
        .unwrap()
        .collect()
        .await
        .unwrap();
    assert_eq!(batches[0].num_rows(), 1);

    // L2 regression: nested Binary inside Struct is rejected at planning time even under on_error='null'.
    sql(&ctx, "SET decisions.on_error = 'null'")
        .await
        .unwrap()
        .collect()
        .await
        .unwrap();
    let bin_struct = arrow::array::StructArray::from(vec![(
        Arc::new(arrow::datatypes::Field::new(
            "raw",
            arrow::datatypes::DataType::Binary,
            false,
        )),
        Arc::new(arrow::array::BinaryArray::from_vec(vec![b"abc"])) as arrow::array::ArrayRef,
    )]);
    let bin_batch = arrow::record_batch::RecordBatch::try_new(
        Arc::new(arrow::datatypes::Schema::new(vec![
            arrow::datatypes::Field::new("s", bin_struct.data_type().clone(), false),
        ])),
        vec![Arc::new(bin_struct)],
    )
    .unwrap();
    ctx.register_batch("bin_struct_tbl", bin_batch).unwrap();
    assert!(sql(&ctx, "SELECT noul(s, 'Q?') FROM bin_struct_tbl")
        .await
        .is_err());

    // M4 regression: Parquet Variant literal with FieldMetadata passes DecisionsPlanningValidator.
    use parquet::variant::VariantBuilderExt;
    let mut vb = parquet::variant::VariantArrayBuilder::new(1);
    vb.append_value("hello-variant");
    let va = vb.build();
    let vf = va.field("v");
    let scalar =
        datafusion::common::ScalarValue::try_from_array(&arrow::array::ArrayRef::from(va), 0)
            .unwrap();
    let meta = datafusion::common::metadata::FieldMetadata::from(vf.metadata());
    let noul_udf = ctx.state().scalar_functions().get("noul").unwrap().clone();
    let expr = noul_udf.call(vec![
        datafusion::logical_expr::Expr::Literal(scalar, Some(meta)),
        datafusion::logical_expr::lit("Q?"),
        datafusion::logical_expr::lit(datafusion::common::ScalarValue::Utf8(None)),
        datafusion::logical_expr::lit(datafusion::common::ScalarValue::Utf8(None)),
    ]);
    let df = ctx.read_empty().unwrap().select(vec![expr]).unwrap();
    let batches = df.collect().await.unwrap();
    assert_eq!(batches[0].num_rows(), 1); // planned, analyzed, and executed Variant literal cleanly!

    server.abort();
}

#[tokio::test]
async fn round4_fatal_retries_inflight_failure_coalescing_unions_positions_score_clamp_and_unpriced(
) {
    use std::sync::atomic::{AtomicUsize, Ordering};

    // 1. GPT-H1: with_retry_statuses(vec![401]) stays fatal on both retry exhaustion and Retry-After overflow.
    let retry_401_app = Router::new().route(
        "/v1/systemone",
        post(|Json(body): Json<Value>| async move {
            if body["state"].as_str() == Some("retry-after") {
                axum::response::Response::builder()
                    .status(StatusCode::UNAUTHORIZED)
                    .header("retry-after", "120")
                    .body(axum::body::Body::empty())
                    .unwrap()
            } else {
                axum::response::Response::builder()
                    .status(StatusCode::UNAUTHORIZED)
                    .body(axum::body::Body::empty())
                    .unwrap()
            }
        }),
    );
    let (u401, s401) = serve(retry_401_app).await;
    let c401 = datafusion::prelude::SessionContext::new();
    register(
        &c401,
        Arc::new(
            TypeSafe::new(Some("k".into()), &u401)
                .unwrap()
                .with_retry_statuses(vec![401])
                .unwrap(),
        ),
    )
    .unwrap();
    sql(&c401, "SET decisions.on_error = 'null'")
        .await
        .unwrap()
        .collect()
        .await
        .unwrap();
    assert!(sql(&c401, "SELECT noul('retry-after', 'Q?')")
        .await
        .unwrap()
        .collect()
        .await
        .is_err());
    assert!(sql(&c401, "SELECT noul('exhaust', 'Q?')")
        .await
        .unwrap()
        .collect()
        .await
        .is_err());
    s401.abort();

    // 2. Claude-M1: 1 slow row + 7 identical rows with batch_concurrency=8 must NOT re-send
    // on a fatal 401 OR on a 200 whose body exceeds the memory pool.
    for case in ["fatal-401", "huge-200"] {
        let hits = Arc::new(AtomicUsize::new(0));
        let hits_c = hits.clone();
        let big_body = Arc::new(format!(
            r#"{{"answers":{{}},"pad":"{}"}}"#,
            "z".repeat(400_000)
        ));
        let app = Router::new().route(
            "/v1/systemone",
            post(move |Json(body): Json<Value>| {
                let hits_c = hits_c.clone();
                let big_body = big_body.clone();
                async move {
                    hits_c.fetch_add(1, Ordering::SeqCst);
                    if body["state"].as_str() == Some("slow") {
                        tokio::time::sleep(std::time::Duration::from_millis(80)).await;
                        return (
                            StatusCode::OK,
                            r#"{"answers":{"q0":{"type":"noul","noul":0.5}}}"#.to_owned(),
                        );
                    }
                    if case == "fatal-401" {
                        (StatusCode::UNAUTHORIZED, String::new())
                    } else {
                        (StatusCode::OK, big_body.as_ref().clone())
                    }
                }
            }),
        );
        let (u, s) = serve(app).await;
        let runtime = datafusion::execution::runtime_env::RuntimeEnvBuilder::new()
            .with_memory_limit(128 * 1024, 1.0)
            .build_arc()
            .unwrap();
        let ctx = datafusion::prelude::SessionContext::new_with_config_rt(
            datafusion::prelude::SessionConfig::new().with_target_partitions(1),
            runtime,
        );
        register(
            &ctx,
            Arc::new(
                TypeSafe::new(Some("k".into()), &u)
                    .unwrap()
                    .with_max_concurrency(8)
                    .unwrap()
                    .with_batch_concurrency(8)
                    .unwrap(),
            ),
        )
        .unwrap();
        let res = sql(
            &ctx,
            "SELECT noul(v, 'Q?') FROM (VALUES ('slow'),('dup'),('dup'),('dup'),('dup'),('dup'),('dup'),('dup')) AS t(v)",
        )
        .await
        .unwrap()
        .collect()
        .await;
        assert!(res.is_err(), "expected failure for {case}");
        assert_eq!(
            hits.load(Ordering::SeqCst),
            2,
            "case {case} must send only 1 slow + 1 duplicate request"
        );
        s.abort();
    }

    // 3. Claude-L1 + GPT-M2: arbitrary Union<Int32, Binary> rejected at planning time under on_error='null'.
    let ok_app = Router::new().route(
        "/v1/systemone",
        post(|Json(body): Json<Value>| async move {
            let kind = body["questions"]["q0"]["type"].as_str().unwrap_or("noul");
            if kind == "score" {
                let s = if body["state"].as_str() == Some("low") {
                    -0.0000005
                } else {
                    2.0000005
                };
                Json(json!({"answers": {"q0": {"type": "score", "score": s}}}))
            } else {
                Json(json!({"answers": {"q0": {"type": "noul", "noul": 0.5}}}))
            }
        }),
    );
    let (ok_url, ok_server) = serve(ok_app).await;
    let mut ctx = datafusion::prelude::SessionContext::new();
    datafusion_functions_json::register_all(&mut ctx).unwrap();
    register(
        &ctx,
        Arc::new(TypeSafe::new(Some("k".into()), &ok_url).unwrap()),
    )
    .unwrap();
    sql(&ctx, "SET decisions.on_error = 'null'")
        .await
        .unwrap()
        .collect()
        .await
        .unwrap();
    let union_fields = arrow::datatypes::UnionFields::try_new(
        vec![0, 1],
        vec![
            arrow::datatypes::Field::new("i", arrow::datatypes::DataType::Int32, false),
            arrow::datatypes::Field::new("b", arrow::datatypes::DataType::Binary, false),
        ],
    )
    .unwrap();
    let union_arr = arrow::array::UnionArray::try_new(
        union_fields.clone(),
        arrow::buffer::ScalarBuffer::from(vec![0i8]),
        Some(arrow::buffer::ScalarBuffer::from(vec![0i32])),
        vec![
            Arc::new(arrow::array::Int32Array::from(vec![1])) as arrow::array::ArrayRef,
            Arc::new(arrow::array::BinaryArray::from_vec(vec![b"x"])) as arrow::array::ArrayRef,
        ],
    )
    .unwrap();
    let u_batch = arrow::record_batch::RecordBatch::try_new(
        Arc::new(arrow::datatypes::Schema::new(vec![
            arrow::datatypes::Field::new(
                "u",
                arrow::datatypes::DataType::Union(union_fields, arrow::datatypes::UnionMode::Dense),
                false,
            ),
        ])),
        vec![Arc::new(union_arr)],
    )
    .unwrap();
    ctx.register_batch("bad_union_tbl", u_batch).unwrap();
    assert!(sql(&ctx, "SELECT noul(u, 'Q?') FROM bad_union_tbl")
        .await
        .is_err());
    // Supported datafusion-functions-json union still succeeds!
    let json_union = sql(&ctx, r#"SELECT noul(json_get('{"a":"hi"}', 'a'), 'Q?')"#)
        .await
        .unwrap()
        .collect()
        .await
        .unwrap();
    assert_eq!(json_union[0].num_rows(), 1);

    // 4. Claude-L2: unsupported SQL position (`ORDER BY noul(...)`) fails with a helpful Plan error.
    let err = sql(
        &ctx,
        "SELECT v FROM (VALUES ('a'),('b')) AS t(v) ORDER BY noul(v, 'Q?')",
    )
    .await
    .unwrap()
    .collect()
    .await
    .unwrap_err()
    .to_string();
    assert!(
        err.contains("subquery") || err.contains("CTE"),
        "expected helpful subquery/CTE guidance, got: {err}"
    );
    assert!(!err.contains("filing a bug report"), "{err}");

    // 5. Claude-L3: proportional score rounding tolerance & clamping to 0..=max_score.
    let batches = sql(
        &ctx,
        r#"SELECT score(v, 'Rate?', '["a","b","c"]')['score'] FROM (VALUES ('high'),('low')) AS t(v)"#,
    )
    .await
    .unwrap()
    .collect()
    .await
    .unwrap();
    let scores = batches[0]
        .column(0)
        .as_any()
        .downcast_ref::<arrow::array::Float64Array>()
        .unwrap();
    assert_eq!(scores.value(0), 2.0);
    assert_eq!(scores.value(1), 0.0);
    ok_server.abort();

    // 6. Claude-L5: server dropping TCP connection after reading request records unpriced_requests=1.
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let drop_addr = listener.local_addr().unwrap();
    let drop_server = tokio::spawn(async move {
        use tokio::io::AsyncReadExt;
        if let Ok((mut sock, _)) = listener.accept().await {
            let mut buf = [0u8; 4096];
            let _ = sock.read(&mut buf).await;
            drop(sock); // close without sending HTTP status headers
        }
    });
    let drop_provider = TypeSafe::new(Some("k".into()), &format!("http://{drop_addr}")).unwrap();
    let req: datafusion_decisions::DecisionRequest = serde_json::from_value(json!({
        "model": "jev-1.16.0",
        "input": "x",
        "questions": {"q0": {"type": "noul", "instructions": "Q?"}}
    }))
    .unwrap();
    let metrics_set = datafusion::physical_plan::metrics::ExecutionPlanMetricsSet::new();
    let metrics = datafusion_decisions::DecisionMetrics::new(&metrics_set, 0);
    assert!(drop_provider.send(&req, "noul", &metrics).await.is_err());
    assert_eq!(metrics.requests.value(), 1);
    assert_eq!(metrics.unpriced_requests.value(), 1);
    drop_server.abort();
}

#[tokio::test]
async fn round5_large_window_duplicates_abort_propagation_multi_column_pool_values_and_volatile() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    // 1. Claude-H1: 256-row concurrent window with trailing & scattered duplicates succeeds
    // on BOTH multi-thread and current-thread Tokio runtimes without any LIFO wakeup crash.
    let hits = Arc::new(AtomicUsize::new(0));
    let hits_c = hits.clone();
    let dup_app = Router::new().route(
        "/v1/systemone",
        post(move || {
            let hits_c = hits_c.clone();
            async move {
                hits_c.fetch_add(1, Ordering::SeqCst);
                Json(json!({"answers": {"q0": {"type": "noul", "noul": 0.6}}}))
            }
        }),
    );
    let (dup_url, dup_server) = serve(dup_app).await;
    let run_256 = |url: String| async move {
        let ctx = datafusion::prelude::SessionContext::new_with_config(
            datafusion::prelude::SessionConfig::new()
                .with_target_partitions(1)
                .with_batch_size(256),
        );
        register(
            &ctx,
            Arc::new(
                TypeSafe::new(Some("k".into()), &url)
                    .unwrap()
                    .with_max_concurrency(32)
                    .unwrap()
                    .with_batch_concurrency(256)
                    .unwrap(),
            ),
        )
        .unwrap();
        // Last two rows (255, 256) share the same input; 255 distinct inputs total.
        let batches = sql(
            &ctx,
            "SELECT noul(CASE WHEN value = 256 THEN 'row-255' ELSE 'row-' || CAST(value AS VARCHAR) END, 'Q?') FROM generate_series(1, 256)",
        )
        .await
        .unwrap()
        .collect()
        .await
        .unwrap();
        assert_eq!(batches.iter().map(|b| b.num_rows()).sum::<usize>(), 256);
    };
    hits.store(0, Ordering::SeqCst);
    run_256(dup_url.clone()).await;
    assert_eq!(hits.load(Ordering::SeqCst), 255);

    // Also exercise on a dedicated current-thread Tokio runtime (exact Tokio 128-poll LIFO repro).
    hits.store(0, Ordering::SeqCst);
    let url_ct = dup_url.clone();
    tokio::task::spawn_blocking(move || {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        rt.block_on(run_256(url_ct));
    })
    .await
    .unwrap();
    assert_eq!(hits.load(Ordering::SeqCst), 255);

    // 2. Claude-L2 + L3: VALUES and nested decision calls produce actionable Plan errors.
    let v_ctx = datafusion::prelude::SessionContext::new();
    register(
        &v_ctx,
        Arc::new(TypeSafe::new(Some("k".into()), &dup_url).unwrap()),
    )
    .unwrap();
    let err = sql(&v_ctx, "SELECT * FROM (VALUES (noul('a', 'Q?'))) AS t(p)")
        .await
        .unwrap_err()
        .to_string();
    assert!(err.contains("VALUES"), "{err}");
    assert!(!err.contains("filing a bug report"), "{err}");
    let err = sql(
        &v_ctx,
        "SELECT noul(CAST(noul('a', 'Q?') AS VARCHAR), 'Q?')",
    )
    .await
    .unwrap()
    .collect()
    .await
    .unwrap_err()
    .to_string();
    assert!(err.contains("nested inside another decision call"), "{err}");

    // 3. Claude-L4: volatile argument `uuid()` is NOT reused across SELECT and WHERE.
    hits.store(0, Ordering::SeqCst);
    let _ = sql(
        &v_ctx,
        "SELECT noul(CAST(uuid() AS VARCHAR), 'Q?') FROM generate_series(1, 4) WHERE noul(CAST(uuid() AS VARCHAR), 'Q?') > 0.1",
    )
    .await
    .unwrap()
    .collect()
    .await
    .unwrap();
    assert_eq!(
        hits.load(Ordering::SeqCst),
        8,
        "volatile uuid() arguments must not be merged across SELECT and WHERE"
    );

    // 4. Claude-L1: concurrent window with a local error at the end sends 0 HTTP requests.
    hits.store(0, Ordering::SeqCst);
    let l1_ctx = datafusion::prelude::SessionContext::new_with_config(
        datafusion::prelude::SessionConfig::new().with_target_partitions(1),
    );
    register(
        &l1_ctx,
        Arc::new(
            TypeSafe::new(Some("k".into()), &dup_url)
                .unwrap()
                .with_max_concurrency(32)
                .unwrap()
                .with_batch_concurrency(32)
                .unwrap(),
        ),
    )
    .unwrap();
    let res = sql(
        &l1_ctx,
        "SELECT noul(CASE WHEN value = 32 THEN '[1e400]' ELSE 'ok-' || CAST(value AS VARCHAR) END, 'Q?') FROM generate_series(1, 32)",
    )
    .await
    .unwrap()
    .collect()
    .await;
    assert!(res.is_err());
    assert_eq!(hits.load(Ordering::SeqCst), 0);
    dup_server.abort();

    // 5. Claude-M1: post-permit abort check stops queued rows when row 1 fails with 401 while row 0 is slow.
    let sent = Arc::new(AtomicUsize::new(0));
    let sent_c = sent.clone();
    let abort_app = Router::new().route(
        "/v1/systemone",
        post(move |Json(body): Json<Value>| {
            let sent_c = sent_c.clone();
            async move {
                sent_c.fetch_add(1, Ordering::SeqCst);
                let s = body["state"].as_str().unwrap_or("");
                if s == "r-1" {
                    tokio::time::sleep(std::time::Duration::from_millis(300)).await;
                    (
                        StatusCode::OK,
                        r#"{"answers":{"q0":{"type":"noul","noul":0.5}}}"#.to_owned(),
                    )
                } else {
                    (StatusCode::UNAUTHORIZED, String::new())
                }
            }
        }),
    );
    let (abort_url, abort_server) = serve(abort_app).await;
    let abort_ctx = datafusion::prelude::SessionContext::new_with_config(
        datafusion::prelude::SessionConfig::new().with_target_partitions(1),
    );
    register(
        &abort_ctx,
        Arc::new(
            TypeSafe::new(Some("k".into()), &abort_url)
                .unwrap()
                .with_max_concurrency(4)
                .unwrap()
                .with_batch_concurrency(40)
                .unwrap(),
        ),
    )
    .unwrap();
    let res = sql(
        &abort_ctx,
        "SELECT noul('r-' || CAST(value AS VARCHAR), 'Q?') FROM generate_series(1, 40)",
    )
    .await
    .unwrap()
    .collect()
    .await;
    assert!(res.is_err());
    assert!(
        sent.load(Ordering::SeqCst) <= 8,
        "post-permit abort must stop queued rows; sent {}",
        sent.load(Ordering::SeqCst)
    );
    abort_server.abort();

    // 6. Claude-M2: 6 `decisions()` columns holding 100 x 100 KB each cannot bypass a 12 MB GreedyMemoryPool.
    let big_resp = Arc::new(format!(
        r#"{{"answers":{{}},"pad":"{}"}}"#,
        "a".repeat(100_000)
    ));
    let big_resp_c = big_resp.clone();
    let pool_app = Router::new().route(
        "/v1/systemone",
        post(move || {
            let body = big_resp_c.as_ref().clone();
            async move { body }
        }),
    );
    let (pool_url, pool_server) = serve(pool_app).await;
    let runtime = datafusion::execution::runtime_env::RuntimeEnvBuilder::new()
        .with_memory_limit(12 * 1024 * 1024, 1.0)
        .build_arc()
        .unwrap();
    let pool_ctx = datafusion::prelude::SessionContext::new_with_config_rt(
        datafusion::prelude::SessionConfig::new()
            .with_target_partitions(1)
            .with_batch_size(100),
        runtime,
    );
    register(
        &pool_ctx,
        Arc::new(TypeSafe::new(Some("k".into()), &pool_url).unwrap()),
    )
    .unwrap();
    let q = r#"{"q0":{"type":"noul","instructions":"Q?"}}"#;
    let err = sql(
        &pool_ctx,
        &format!(
            "SELECT decisions('s1','{q}') AS c1, decisions('s2','{q}') AS c2, decisions('s3','{q}') AS c3, decisions('s4','{q}') AS c4, decisions('s5','{q}') AS c5, decisions('s6','{q}') AS c6 FROM generate_series(1, 100)"
        ),
    )
    .await
    .unwrap()
    .collect()
    .await
    .unwrap_err()
    .to_string();
    assert!(
        err.contains("Resources exhausted") || err.contains("memory"),
        "expected multi-column memory pool enforcement, got: {err}"
    );
    pool_server.abort();

    // 7. GPT-H1: stalled 401 error body times out cleanly within ~5s and stays fatal under on_error='null'.
    let stall_401_app = Router::new().route(
        "/v1/systemone",
        post(|| async move {
            use futures::StreamExt;
            let first = futures::stream::once(async {
                Ok::<_, std::io::Error>(axum::body::Bytes::from_static(b"{\"error\":"))
            });
            let rest = futures::stream::pending::<std::io::Result<axum::body::Bytes>>();
            axum::response::Response::builder()
                .status(StatusCode::UNAUTHORIZED)
                .body(axum::body::Body::from_stream(first.chain(rest)))
                .unwrap()
        }),
    );
    let (s401_url, s401_server) = serve(stall_401_app).await;
    let s401_ctx = datafusion::prelude::SessionContext::new();
    register(
        &s401_ctx,
        Arc::new(TypeSafe::new(Some("k".into()), &s401_url).unwrap()),
    )
    .unwrap();
    sql(&s401_ctx, "SET decisions.on_error = 'null'")
        .await
        .unwrap()
        .collect()
        .await
        .unwrap();
    let err = sql(&s401_ctx, "SELECT noul('x', 'Q?')")
        .await
        .unwrap()
        .collect()
        .await
        .unwrap_err()
        .to_string();
    assert!(err.contains("401"), "expected fatal HTTP 401, got: {err}");
    s401_server.abort();
}

#[tokio::test]
async fn round6_root_error_fast_abort_typed_refusal_abort_and_retry_fatal_status() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    // 1. Claude-M1 + GPT-M2: row 1 gets 429 Retry-After: 15 while row 2 gets 401.
    // Must return the real 401 error (never a generic "aborted" message) immediately
    // without waiting 15 seconds, under both `fail` and `null` policies.
    let m1_app = Router::new().route(
        "/v1/systemone",
        post(|Json(body): Json<Value>| async move {
            if body["state"].as_str() == Some("r-1") {
                axum::response::Response::builder()
                    .status(StatusCode::TOO_MANY_REQUESTS)
                    .header("retry-after", "15")
                    .body(axum::body::Body::empty())
                    .unwrap()
            } else {
                axum::response::Response::builder()
                    .status(StatusCode::UNAUTHORIZED)
                    .body(axum::body::Body::empty())
                    .unwrap()
            }
        }),
    );
    let (m1_url, m1_server) = serve(m1_app).await;
    for policy in ["fail", "null"] {
        let ctx = datafusion::prelude::SessionContext::new_with_config(
            datafusion::prelude::SessionConfig::new().with_target_partitions(1),
        );
        register(
            &ctx,
            Arc::new(
                TypeSafe::new(Some("k".into()), &m1_url)
                    .unwrap()
                    .with_max_concurrency(8)
                    .unwrap()
                    .with_batch_concurrency(40)
                    .unwrap(),
            ),
        )
        .unwrap();
        sql(&ctx, &format!("SET decisions.on_error = '{policy}'"))
            .await
            .unwrap()
            .collect()
            .await
            .unwrap();
        let started = std::time::Instant::now();
        let err = sql(
            &ctx,
            "SELECT noul('r-' || CAST(value AS VARCHAR), 'Q?') FROM generate_series(1, 40)",
        )
        .await
        .unwrap()
        .collect()
        .await
        .unwrap_err()
        .to_string();
        assert!(
            started.elapsed() < std::time::Duration::from_secs(3),
            "policy={policy}: should interrupt Retry-After sleep promptly, took {:?}",
            started.elapsed()
        );
        assert!(
            err.contains("401") && err.contains("TYPESAFE_API_KEY"),
            "policy={policy}: expected real 401 diagnostic, got: {err}"
        );
        assert!(
            !err.contains("aborted"),
            "policy={policy}: abort sentinel must never mask root error: {err}"
        );
    }
    m1_server.abort();

    // 2. Claude-M2 + GPT-H2: typed refusal and missing-answer responses on row 2 behind a slow
    // row 1 must abort immediately under `fail` policy so queued rows are not sent.
    for (label, bad_body, expected_substr) in [
        (
            "refusal",
            r#"{"answers":{"q0":{"type":"refusal"}}}"#,
            "refused question 'q0'",
        ),
        ("missing_q0", r#"{"answers":{}}"#, "missing answers.q0"),
    ] {
        let sent = Arc::new(AtomicUsize::new(0));
        let sent_c = sent.clone();
        let bad_body = bad_body.to_owned();
        let app = Router::new().route(
            "/v1/systemone",
            post(move |Json(body): Json<Value>| {
                let sent_c = sent_c.clone();
                let bad_body = bad_body.clone();
                async move {
                    sent_c.fetch_add(1, Ordering::SeqCst);
                    if body["state"].as_str() == Some("r-1") {
                        tokio::time::sleep(std::time::Duration::from_millis(400)).await;
                        (
                            StatusCode::OK,
                            r#"{"answers":{"q0":{"type":"noul","noul":0.5}}}"#.to_owned(),
                        )
                    } else {
                        (StatusCode::OK, bad_body)
                    }
                }
            }),
        );
        let (url, server) = serve(app).await;
        let ctx = datafusion::prelude::SessionContext::new_with_config(
            datafusion::prelude::SessionConfig::new().with_target_partitions(1),
        );
        register(
            &ctx,
            Arc::new(
                TypeSafe::new(Some("k".into()), &url)
                    .unwrap()
                    .with_max_concurrency(4)
                    .unwrap()
                    .with_batch_concurrency(40)
                    .unwrap(),
            ),
        )
        .unwrap();
        let err = sql(
            &ctx,
            "SELECT noul('r-' || CAST(value AS VARCHAR), 'Q?') FROM generate_series(1, 40)",
        )
        .await
        .unwrap()
        .collect()
        .await
        .unwrap_err()
        .to_string();
        assert!(
            err.contains(expected_substr),
            "{label}: expected {expected_substr}, got: {err}"
        );
        assert!(
            sent.load(Ordering::SeqCst) <= 8,
            "{label}: expected fast abort to stop queued rows, sent {}",
            sent.load(Ordering::SeqCst)
        );
        server.abort();
    }

    // 3. GPT-H1a: custom retry on 401 followed by recoverable 503 must remain fatal 401 under `null`.
    let attempt = Arc::new(AtomicUsize::new(0));
    let attempt_c = attempt.clone();
    let h1a_app = Router::new().route(
        "/v1/systemone",
        post(move || {
            let attempt_c = attempt_c.clone();
            async move {
                let n = attempt_c.fetch_add(1, Ordering::SeqCst);
                if n == 0 {
                    StatusCode::UNAUTHORIZED
                } else {
                    StatusCode::SERVICE_UNAVAILABLE
                }
            }
        }),
    );
    let (h1a_url, h1a_server) = serve(h1a_app).await;
    let h1a_ctx = datafusion::prelude::SessionContext::new();
    register(
        &h1a_ctx,
        Arc::new(
            TypeSafe::new(Some("k".into()), &h1a_url)
                .unwrap()
                .with_retry_statuses(vec![401])
                .unwrap(),
        ),
    )
    .unwrap();
    sql(&h1a_ctx, "SET decisions.on_error = 'null'")
        .await
        .unwrap()
        .collect()
        .await
        .unwrap();
    let err = sql(&h1a_ctx, "SELECT noul('x', 'Q?')")
        .await
        .unwrap()
        .collect()
        .await
        .unwrap_err()
        .to_string();
    assert!(
        err.contains("401"),
        "401 -> 503 must stay fatal 401, got: {err}"
    );
    h1a_server.abort();

    // 4. GPT-H1b: custom retry on 401 followed by TCP drop (transport error) must stay fatal 401.
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let h1b_addr = listener.local_addr().unwrap();
    let h1b_server = tokio::spawn(async move {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        for i in 0..2 {
            if let Ok((mut sock, _)) = listener.accept().await {
                let mut buf = [0u8; 4096];
                let _ = sock.read(&mut buf).await;
                if i == 0 {
                    let _ = sock
                        .write_all(b"HTTP/1.1 401 Unauthorized\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
                        .await;
                }
                drop(sock); // attempt 2 drops connection without HTTP headers
            }
        }
    });
    let h1b_ctx = datafusion::prelude::SessionContext::new();
    register(
        &h1b_ctx,
        Arc::new(
            TypeSafe::new(Some("k".into()), &format!("http://{h1b_addr}"))
                .unwrap()
                .with_retry_statuses(vec![401])
                .unwrap(),
        ),
    )
    .unwrap();
    sql(&h1b_ctx, "SET decisions.on_error = 'null'")
        .await
        .unwrap()
        .collect()
        .await
        .unwrap();
    let err = sql(&h1b_ctx, "SELECT noul('x', 'Q?')")
        .await
        .unwrap()
        .collect()
        .await
        .unwrap_err()
        .to_string();
    assert!(
        err.contains("401"),
        "401 -> transport error must stay fatal 401, got: {err}"
    );
    h1b_server.abort();

    // 5. Claude-L1: custom retry on 404 followed by HTTP 200 whose body fails to read
    // clears `last_fatal_status` on 200, so under `on_error = 'null'` it yields NULL (not stale 404).
    let l1_attempt = Arc::new(AtomicUsize::new(0));
    let l1_attempt_c = l1_attempt.clone();
    let l1_app = Router::new().route(
        "/v1/systemone",
        post(move || {
            let l1_attempt_c = l1_attempt_c.clone();
            async move {
                let n = l1_attempt_c.fetch_add(1, Ordering::SeqCst);
                if n == 0 {
                    axum::response::Response::builder()
                        .status(StatusCode::NOT_FOUND)
                        .body(axum::body::Body::empty())
                        .unwrap()
                } else {
                    // Return HTTP 200 with a body that exceeds max_response_bytes (local 200 read error)
                    axum::response::Response::builder()
                        .status(StatusCode::OK)
                        .body(axum::body::Body::from("x".repeat(4096)))
                        .unwrap()
                }
            }
        }),
    );
    let (l1_url, l1_server) = serve(l1_app).await;
    let l1_ctx = datafusion::prelude::SessionContext::new();
    register(
        &l1_ctx,
        Arc::new(
            TypeSafe::new(Some("k".into()), &l1_url)
                .unwrap()
                .with_retry_statuses(vec![404])
                .unwrap()
                .with_max_response_bytes(1024)
                .unwrap(),
        ),
    )
    .unwrap();
    sql(&l1_ctx, "SET decisions.on_error = 'null'")
        .await
        .unwrap()
        .collect()
        .await
        .unwrap();
    let batches = sql(&l1_ctx, "SELECT noul('x', 'Q?')")
        .await
        .unwrap()
        .collect()
        .await
        .unwrap();
    assert_eq!(batches[0].num_rows(), 1);
    assert!(
        batches[0].column(0).is_null(0),
        "404 -> 200 body failure must clear stale 404 and return NULL under null policy"
    );
    l1_server.abort();
}

#[tokio::test]
async fn round7_retried_400_403_classification_deep_decisions_safety_and_barrier_fast_abort() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    // 1. Retried HTTP 403/400 fatal errors (403 PERMISSION_DENIED -> 503, 400 unknown_model -> 503)
    // must remain fatal under `on_error = 'null'`.
    for (label, first_status, first_body, expected_code) in [
        (
            "403_perm_to_503",
            StatusCode::FORBIDDEN,
            r#"{"error":{"code":403,"status":"PERMISSION_DENIED","message":"denied"}}"#,
            "403",
        ),
        (
            "400_unknown_model_to_503",
            StatusCode::BAD_REQUEST,
            r#"{"detail":{"code":"unknown_model","message":"no such model"}}"#,
            "400",
        ),
    ] {
        let attempt = Arc::new(AtomicUsize::new(0));
        let attempt_c = attempt.clone();
        let first_body = first_body.to_owned();
        let app = Router::new().route(
            "/v1/systemone",
            post(move || {
                let attempt_c = attempt_c.clone();
                let first_body = first_body.clone();
                async move {
                    if attempt_c.fetch_add(1, Ordering::SeqCst) == 0 {
                        (first_status, first_body)
                    } else {
                        (StatusCode::SERVICE_UNAVAILABLE, String::new())
                    }
                }
            }),
        );
        let (url, server) = serve(app).await;
        let ctx = datafusion::prelude::SessionContext::new();
        register(
            &ctx,
            Arc::new(
                TypeSafe::new(Some("k".into()), &url)
                    .unwrap()
                    .with_retry_statuses(vec![400, 403])
                    .unwrap(),
            ),
        )
        .unwrap();
        sql(&ctx, "SET decisions.on_error = 'null'")
            .await
            .unwrap()
            .collect()
            .await
            .unwrap();
        let err = sql(&ctx, "SELECT noul('x', 'Q?')")
            .await
            .unwrap()
            .collect()
            .await
            .unwrap_err()
            .to_string();
        assert!(
            err.contains(expected_code),
            "{label}: expected fatal HTTP {expected_code}, got: {err}"
        );
        server.abort();
    }

    // 2. Row-recoverable 403 moderation / 400 max_tokens_exceeded with long Retry-After,
    // plus 401 -> 403 moderation, must return SQL NULL under `on_error = 'null'`.
    for (label, retry_list, seq) in [
        (
            "403_moderation_retry_after_120",
            vec![403],
            vec![(
                StatusCode::FORBIDDEN,
                Some("120"),
                r#"{"error":{"code":403,"message":"moderation","metadata":{"reasons":["flagged"]}}}"#,
            )],
        ),
        (
            "400_max_tokens_retry_after_120",
            vec![400],
            vec![(
                StatusCode::BAD_REQUEST,
                Some("120"),
                r#"{"detail":{"code":"max_tokens_exceeded","message":"too long"}}"#,
            )],
        ),
        (
            "401_then_403_moderation",
            vec![401],
            vec![
                (StatusCode::UNAUTHORIZED, None, ""),
                (
                    StatusCode::FORBIDDEN,
                    None,
                    r#"{"error":{"code":403,"message":"moderation","metadata":{"reasons":["flagged"]}}}"#,
                ),
            ],
        ),
    ] {
        let attempt = Arc::new(AtomicUsize::new(0));
        let attempt_c = attempt.clone();
        let seq: Vec<(StatusCode, Option<&'static str>, &'static str)> = seq;
        let app = Router::new().route(
            "/v1/systemone",
            post(move || {
                let attempt_c = attempt_c.clone();
                let seq = seq.clone();
                async move {
                    let idx = attempt_c.fetch_add(1, Ordering::SeqCst);
                    let (status, ra, body) = seq[idx.min(seq.len() - 1)];
                    let mut builder = axum::response::Response::builder().status(status);
                    if let Some(ra) = ra {
                        builder = builder.header("retry-after", ra);
                    }
                    builder.body(axum::body::Body::from(body)).unwrap()
                }
            }),
        );
        let (url, server) = serve(app).await;
        let ctx = datafusion::prelude::SessionContext::new();
        register(
            &ctx,
            Arc::new(
                TypeSafe::new(Some("k".into()), &url)
                    .unwrap()
                    .with_retry_statuses(retry_list)
                    .unwrap(),
            ),
        )
        .unwrap();
        sql(&ctx, "SET decisions.on_error = 'null'")
            .await
            .unwrap()
            .collect()
            .await
            .unwrap();
        let batches = sql(&ctx, "SELECT noul('x', 'Q?')")
            .await
            .unwrap()
            .collect()
            .await
            .unwrap();
        assert_eq!(batches[0].num_rows(), 1, "{label}");
        assert!(
            batches[0].column(0).is_null(0),
            "{label}: expected recoverable SQL NULL under null policy"
        );
        server.abort();
    }

    // 3. GPT-Medium: `decisions()` catches `prompt_feedback.block_reason` even when a sibling
    // extension field is nested > 128 levels deep (200 levels).
    let deep_ext = format!("{}{}", "[".repeat(200), "]".repeat(200));
    let deep_safety_body = Arc::new(format!(
        r#"{{"extension":{deep_ext},"answers":{{}},"prompt_feedback":{{"block_reason":"safety"}}}}"#
    ));
    let deep_body_c = deep_safety_body.clone();
    let deep_app = Router::new().route(
        "/v1/systemone",
        post(move || {
            let body = deep_body_c.as_ref().clone();
            async move { body }
        }),
    );
    let (deep_url, deep_server) = serve(deep_app).await;
    let deep_ctx = datafusion::prelude::SessionContext::new();
    register(
        &deep_ctx,
        Arc::new(TypeSafe::new(Some("k".into()), &deep_url).unwrap()),
    )
    .unwrap();
    let err = sql(
        &deep_ctx,
        r#"SELECT decisions('x', '{"q0":{"type":"noul","instructions":"Q?"}}')"#,
    )
    .await
    .unwrap()
    .collect()
    .await
    .unwrap_err()
    .to_string();
    assert!(
        err.contains("blocked") && err.contains("safety"),
        "expected safety block error on deeply nested decisions() response, got: {err}"
    );
    deep_server.abort();

    // 4. GPT-Low (strengthened in Round 8): barrier-gated fast-abort across `noul`, `choice`, and `score`.
    // Refusal responses wait until row 1 has actually arrived and parked at `release_row1`,
    // proving row 1 is held indefinitely when the query terminates immediately.
    for (label, query) in [
        (
            "noul",
            "SELECT noul('r-' || CAST(value AS VARCHAR), 'Q?') FROM generate_series(1, 20)",
        ),
        (
            "choice",
            r#"SELECT choice('r-' || CAST(value AS VARCHAR), 'Q?', '{"a":"A","b":"B"}') FROM generate_series(1, 20)"#,
        ),
        (
            "score",
            r#"SELECT score('r-' || CAST(value AS VARCHAR), 'Q?', '["low","high"]') FROM generate_series(1, 20)"#,
        ),
    ] {
        let row1_started = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let row1_started_c = row1_started.clone();
        let row1_arrived = Arc::new(tokio::sync::Notify::new());
        let row1_arrived_c = row1_arrived.clone();
        let release_row1 = Arc::new(tokio::sync::Notify::new());
        let release_c = release_row1.clone();
        let sent = Arc::new(AtomicUsize::new(0));
        let sent_c = sent.clone();
        let app = Router::new().route(
            "/v1/systemone",
            post(move |Json(body): Json<Value>| {
                let row1_started_c = row1_started_c.clone();
                let row1_arrived_c = row1_arrived_c.clone();
                let release_c = release_c.clone();
                let sent_c = sent_c.clone();
                async move {
                    sent_c.fetch_add(1, Ordering::SeqCst);
                    if body["state"].as_str() == Some("r-1") {
                        row1_started_c.store(true, Ordering::Release);
                        row1_arrived_c.notify_waiters();
                        release_c.notified().await;
                        (
                            StatusCode::OK,
                            r#"{"answers":{"q0":{"type":"noul","noul":0.5}}}"#.to_owned(),
                        )
                    } else {
                        while !row1_started_c.load(Ordering::Acquire) {
                            let wait = row1_arrived_c.notified();
                            tokio::pin!(wait);
                            wait.as_mut().enable();
                            if row1_started_c.load(Ordering::Acquire) {
                                break;
                            }
                            wait.await;
                        }
                        (
                            StatusCode::OK,
                            r#"{"answers":{"q0":{"type":"refusal"}}}"#.to_owned(),
                        )
                    }
                }
            }),
        );
        let (url, server) = serve(app).await;
        let ctx = datafusion::prelude::SessionContext::new_with_config(
            datafusion::prelude::SessionConfig::new().with_target_partitions(1),
        );
        register(
            &ctx,
            Arc::new(
                TypeSafe::new(Some("k".into()), &url)
                    .unwrap()
                    .with_max_concurrency(4)
                    .unwrap()
                    .with_batch_concurrency(20)
                    .unwrap(),
            ),
        )
        .unwrap();
        let df = sql(&ctx, query).await.unwrap();
        let res = tokio::time::timeout(std::time::Duration::from_secs(5), df.collect())
            .await
            .unwrap_or_else(|_| panic!("{label}: query hung waiting on barrier-held row 1"));
        assert!(
            row1_started.load(Ordering::Acquire),
            "{label}: row 1 must have reached the barrier before refusal terminated the query"
        );
        let err = res.unwrap_err().to_string();
        assert!(
            err.contains("refused question 'q0'"),
            "{label}: expected refusal error, got: {err}"
        );
        assert!(
            sent.load(Ordering::SeqCst) <= 8,
            "{label}: expected fast abort to stop queued rows, sent {}",
            sent.load(Ordering::SeqCst)
        );
        release_row1.notify_waiters();
        server.abort();
    }
}

#[tokio::test]
async fn round8_deep_usage_and_error_classification_permission_precedence_and_retry_after_detail() {
    let deep_ext = format!("{}{}", "[".repeat(200), "]".repeat(200));

    // 1. Claude #1: usage & cost are still recorded when a response contains >127-level
    // extension nesting or a serde_json private Number marker collision.
    for (label, sibling) in [
        ("deep_200", format!(r#""ext":{deep_ext}"#)),
        (
            "serde_marker",
            r#""ext":{"$serde_json::private::Number":"zz"}"#.to_owned(),
        ),
    ] {
        let body = Arc::new(format!(
            r#"{{{sibling},"answers":{{"q0":{{"type":"noul","noul":0.5}}}},"usage":{{"input_tokens":1000,"cost":0.5}}}}"#
        ));
        let body_c = body.clone();
        let app = Router::new().route(
            "/api/v1/decisions",
            post(move || {
                let b = body_c.as_ref().clone();
                async move { b }
            }),
        );
        let (url, server) = serve(app).await;
        let provider = OpenRouter::new(Some("k".into()), &url).unwrap();
        let req: datafusion_decisions::DecisionRequest = serde_json::from_value(json!({
            "model": "typesafe/jev-1.16",
            "input": "x",
            "questions": {"q0": {"type": "noul", "instructions": "Q?"}}
        }))
        .unwrap();
        let metrics_set = datafusion::physical_plan::metrics::ExecutionPlanMetricsSet::new();
        let metrics = datafusion_decisions::DecisionMetrics::new(&metrics_set, 0);
        provider.send(&req, "decisions", &metrics).await.unwrap();
        assert_eq!(metrics.input_tokens.value(), 1000, "{label}");
        assert_eq!(
            metrics.estimated_cost_nano_usd.value(),
            500_000_000,
            "{label}"
        );
        assert_eq!(metrics.unpriced_requests.value(), 0, "{label}");
        server.abort();
    }

    // 2. GPT #1 & Claude #2: deeply nested siblings in 400/403 error bodies never break
    // row-level error classification (stay recoverable SQL NULL under `on_error = 'null'`).
    for (label, status, body) in [
        (
            "403_moderation_deep_raw",
            StatusCode::FORBIDDEN,
            format!(
                r#"{{"error":{{"code":403,"message":"moderation","metadata":{{"raw":{deep_ext},"reasons":["flagged"]}}}}}}"#
            ),
        ),
        (
            "400_max_tokens_deep_ext",
            StatusCode::BAD_REQUEST,
            format!(
                r#"{{"ext":{deep_ext},"detail":{{"code":"max_tokens_exceeded","extra":{deep_ext}}}}}"#
            ),
        ),
    ] {
        let body = Arc::new(body);
        let body_c = body.clone();
        let app = Router::new().route(
            "/v1/systemone",
            post(move || {
                let b = body_c.as_ref().clone();
                async move { (status, b) }
            }),
        );
        let (url, server) = serve(app).await;
        let ctx = datafusion::prelude::SessionContext::new();
        register(
            &ctx,
            Arc::new(TypeSafe::new(Some("k".into()), &url).unwrap()),
        )
        .unwrap();
        sql(&ctx, "SET decisions.on_error = 'null'")
            .await
            .unwrap()
            .collect()
            .await
            .unwrap();
        let batches = sql(&ctx, "SELECT noul('x', 'Q?')")
            .await
            .unwrap()
            .collect()
            .await
            .unwrap();
        assert_eq!(batches[0].num_rows(), 1, "{label}");
        assert!(
            batches[0].column(0).is_null(0),
            "{label}: deeply nested recoverable error body must remain SQL NULL"
        );
        server.abort();
    }

    // 3. GPT #2: explicit 403 PERMISSION_DENIED takes precedence over inferred moderation.
    let perm_app = Router::new().route(
        "/v1/systemone",
        post(|| async move {
            (
                StatusCode::FORBIDDEN,
                r#"{"error":{"code":403,"status":"PERMISSION_DENIED","metadata":{"reasons":["policy"]}}}"#,
            )
        }),
    );
    let (perm_url, perm_server) = serve(perm_app).await;
    let perm_ctx = datafusion::prelude::SessionContext::new();
    register(
        &perm_ctx,
        Arc::new(TypeSafe::new(Some("k".into()), &perm_url).unwrap()),
    )
    .unwrap();
    sql(&perm_ctx, "SET decisions.on_error = 'null'")
        .await
        .unwrap()
        .collect()
        .await
        .unwrap();
    let err = sql(&perm_ctx, "SELECT noul('x', 'Q?')")
        .await
        .unwrap()
        .collect()
        .await
        .unwrap_err()
        .to_string();
    assert!(
        err.contains("403") && err.contains("PERMISSION_DENIED"),
        "explicit PERMISSION_DENIED must stay fatal 403, got: {err}"
    );
    perm_server.abort();

    // 4. Claude #3: long Retry-After preserves actionable detail for 400/403/401.
    for (label, status, body, expected_detail) in [
        (
            "400_unknown_model_ra",
            StatusCode::BAD_REQUEST,
            r#"{"detail":{"code":"unknown_model"}}"#,
            "unknown_model",
        ),
        (
            "403_perm_ra",
            StatusCode::FORBIDDEN,
            r#"{"error":{"status":"PERMISSION_DENIED"}}"#,
            "PERMISSION_DENIED",
        ),
        ("401_ra", StatusCode::UNAUTHORIZED, "", "TYPESAFE_API_KEY"),
    ] {
        let app = Router::new().route(
            "/v1/systemone",
            post(move || async move {
                axum::response::Response::builder()
                    .status(status)
                    .header("retry-after", "120")
                    .body(axum::body::Body::from(body))
                    .unwrap()
            }),
        );
        let (url, server) = serve(app).await;
        let ctx = datafusion::prelude::SessionContext::new();
        register(
            &ctx,
            Arc::new(
                TypeSafe::new(Some("k".into()), &url)
                    .unwrap()
                    .with_retry_statuses(vec![400, 401, 403])
                    .unwrap(),
            ),
        )
        .unwrap();
        let err = sql(&ctx, "SELECT noul('x', 'Q?')")
            .await
            .unwrap()
            .collect()
            .await
            .unwrap_err()
            .to_string();
        assert!(
            err.contains(expected_detail) && err.contains("Retry-After"),
            "{label}: expected both '{expected_detail}' and 'Retry-After', got: {err}"
        );
        server.abort();
    }
}

#[tokio::test]
async fn round9_deep_typed_responses_403_precedence_truncated_errors_and_strict_json_validation() {
    let deep_ext = format!("{}{}", "[".repeat(200), "]".repeat(200));

    // 1. Claude #1: `noul`, `choice`, and `score` all succeed when 200-level extensions or
    // serde private Number markers appear both beside `answers` and inside `answers.q0`.
    let noul_body = Arc::new(format!(
        r#"{{"ext":{deep_ext},"m":{{"$serde_json::private::Number":"zz"}},"answers":{{"q0":{{"type":"noul","noul":0.75,"inner_ext":{deep_ext}}}}}}}"#
    ));
    let choice_body = Arc::new(format!(
        r#"{{"ext":{deep_ext},"answers":{{"q0":{{"type":"choice","choice":"a","probabilities":{{"a":0.9,"b":0.1}},"inner_ext":{deep_ext}}}}}}}"#
    ));
    let score_body = Arc::new(format!(
        r#"{{"ext":{deep_ext},"answers":{{"q0":{{"type":"score","score":1.0,"probabilities":{{"0":0.0,"1":1.0}},"legend":{{"0":"low","1":"high"}},"inner_ext":{deep_ext}}}}}}}"#
    ));
    let (nb, cb, sb) = (noul_body.clone(), choice_body.clone(), score_body.clone());
    let deep_typed_app = Router::new().route(
        "/v1/systemone",
        post(move |Json(body): Json<Value>| {
            let (nb, cb, sb) = (nb.clone(), cb.clone(), sb.clone());
            async move {
                match body["questions"]["q0"]["type"].as_str().unwrap_or("") {
                    "noul" => nb.as_ref().clone(),
                    "choice" => cb.as_ref().clone(),
                    _ => sb.as_ref().clone(),
                }
            }
        }),
    );
    let (dt_url, dt_server) = serve(deep_typed_app).await;
    let dt_ctx = datafusion::prelude::SessionContext::new();
    register(
        &dt_ctx,
        Arc::new(TypeSafe::new(Some("k".into()), &dt_url).unwrap()),
    )
    .unwrap();
    let batches = sql(
        &dt_ctx,
        r#"SELECT noul('x','Q?') AS p, choice('x','Q?','{"a":"A","b":"B"}')['choice'] AS c, score('x','Q?','["low","high"]')['score'] AS s"#,
    )
    .await
    .unwrap()
    .collect()
    .await
    .unwrap();
    assert_eq!(batches[0].num_rows(), 1);
    assert_eq!(
        batches[0]
            .column(0)
            .as_any()
            .downcast_ref::<arrow::array::Float64Array>()
            .unwrap()
            .value(0),
        0.75
    );
    assert_eq!(
        batches[0]
            .column(1)
            .as_any()
            .downcast_ref::<arrow::array::StringArray>()
            .unwrap()
            .value(0),
        "a"
    );
    assert_eq!(
        batches[0]
            .column(2)
            .as_any()
            .downcast_ref::<arrow::array::Float64Array>()
            .unwrap()
            .value(0),
        1.0
    );
    dt_server.abort();

    // 2. GPT High #1 & #2 + Claude Medium #2 + GPT Medium #3 & #4:
    // Non-moderation 403s (unknown explicit code/status, null flagged_input,
    // PERMISSION_DENIED + detail moderation, malformed trailing JSON) MUST stay fatal 403.
    for (label, body) in [
        (
            "account_suspended",
            r#"{"error":{"code":403,"status":"ACCOUNT_SUSPENDED","metadata":{"reasons":["billing"]}}}"#,
        ),
        (
            "account_disabled",
            r#"{"error":{"status":"ACCOUNT_DISABLED","metadata":{"reasons":["billing"]}}}"#,
        ),
        (
            "key_disabled",
            r#"{"error":{"code":"key_disabled","metadata":{"reasons":["billing"]}}}"#,
        ),
        (
            "null_flagged_input",
            r#"{"error":{"code":403,"message":"Key limit exceeded","metadata":{"reasons":[],"flagged_input":null}}}"#,
        ),
        (
            "perm_plus_detail_mod",
            r#"{"error":{"status":"PERMISSION_DENIED"},"detail":{"code":"moderation"}}"#,
        ),
        (
            "malformed_trailing_json",
            r#"{"error":{"metadata":{"reasons":[garbage]}}} trailing"#,
        ),
    ] {
        let app = Router::new().route(
            "/v1/systemone",
            post(move || async move { (StatusCode::FORBIDDEN, body) }),
        );
        let (url, server) = serve(app).await;
        let ctx = datafusion::prelude::SessionContext::new();
        register(
            &ctx,
            Arc::new(TypeSafe::new(Some("k".into()), &url).unwrap()),
        )
        .unwrap();
        sql(&ctx, "SET decisions.on_error = 'null'")
            .await
            .unwrap()
            .collect()
            .await
            .unwrap();
        let err = sql(&ctx, "SELECT noul('x', 'Q?')")
            .await
            .unwrap()
            .collect()
            .await
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("403"),
            "{label}: must remain fatal HTTP 403 under null policy, got: {err}"
        );
        server.abort();
    }

    // 3. Claude Low #3 + GPT Low #4: >1 MiB truncated 400 error body genuinely splitting a
    // 3-byte UTF-8 character at the exact 1 MiB cap still classifies `max_tokens_exceeded`.
    let big_utf8 = "€".repeat(400_000); // 1.2 MB of 3-byte UTF-8 characters
    let trunc_body = Arc::new(format!(
        r#"{{"detail":{{"code":"max_tokens_exceeded","input":"x{big_utf8}"}}}}"#
    ));
    let utf8_err = std::str::from_utf8(&trunc_body.as_bytes()[..1_048_576])
        .expect_err("1 MiB slice must split a multi-byte UTF-8 character");
    assert!(
        utf8_err.error_len().is_none(),
        "expected incomplete trailing UTF-8 sequence at 1 MiB boundary"
    );
    let trunc_c = trunc_body.clone();
    let trunc_app = Router::new().route(
        "/v1/systemone",
        post(move || {
            let b = trunc_c.as_ref().clone();
            async move { (StatusCode::BAD_REQUEST, b) }
        }),
    );
    let (trunc_url, trunc_server) = serve(trunc_app).await;
    let trunc_ctx = datafusion::prelude::SessionContext::new();
    register(
        &trunc_ctx,
        Arc::new(TypeSafe::new(Some("k".into()), &trunc_url).unwrap()),
    )
    .unwrap();
    sql(&trunc_ctx, "SET decisions.on_error = 'null'")
        .await
        .unwrap()
        .collect()
        .await
        .unwrap();
    let batches = sql(&trunc_ctx, "SELECT noul('x', 'Q?')")
        .await
        .unwrap()
        .collect()
        .await
        .unwrap();
    assert_eq!(batches[0].num_rows(), 1);
    assert!(
        batches[0].column(0).is_null(0),
        "truncated >1 MiB max_tokens_exceeded 400 must remain recoverable SQL NULL"
    );
    trunc_server.abort();
}

#[tokio::test]
async fn round10_surrogates_error_precedence_reasons_scan_and_truncated_cut_points() {
    // 1. Claude #1: lone UTF-16 surrogate escapes (e.g. truncated emoji `\ud83d`)
    // in 403 moderation, 400 max_tokens_exceeded, and 200 typed responses.
    let noul_surrogate_app = Router::new().route(
        "/v1/systemone",
        post(|| async move {
            r#"{"bad\ud83d":1,"state_text":"cut \ud83d","answers":{"q0":{"type":"noul","noul":0.9}}}"#
        }),
    );
    let (ns_url, ns_server) = serve(noul_surrogate_app).await;
    let ns_ctx = datafusion::prelude::SessionContext::new();
    register(
        &ns_ctx,
        Arc::new(TypeSafe::new(Some("k".into()), &ns_url).unwrap()),
    )
    .unwrap();
    let batches = sql(&ns_ctx, "SELECT noul('x', 'Q?')")
        .await
        .unwrap()
        .collect()
        .await
        .unwrap();
    assert_eq!(
        batches[0]
            .column(0)
            .as_any()
            .downcast_ref::<arrow::array::Float64Array>()
            .unwrap()
            .value(0),
        0.9
    );
    ns_server.abort();

    for (label, status, body) in [
        (
            "403_mod_surrogate_with_reasons",
            StatusCode::FORBIDDEN,
            r#"{"error":{"code":403,"metadata":{"reasons":["violence"],"flagged_input":"bad \ud83d"}}}"#,
        ),
        (
            "403_mod_surrogate_flagged_only",
            StatusCode::FORBIDDEN,
            r#"{"error":{"code":403,"metadata":{"reasons":[],"flagged_input":"bad \ud83d"}}}"#,
        ),
        (
            "403_mod_second_reason_nonempty",
            StatusCode::FORBIDDEN,
            r#"{"error":{"code":403,"metadata":{"reasons":["","hate"]}}}"#,
        ),
        (
            "400_max_tokens_surrogate",
            StatusCode::BAD_REQUEST,
            r#"{"detail":{"code":"max_tokens_exceeded","input":"cut \ud83d"}}"#,
        ),
    ] {
        let app = Router::new().route("/v1/systemone", post(move || async move { (status, body) }));
        let (url, server) = serve(app).await;
        let ctx = datafusion::prelude::SessionContext::new();
        register(
            &ctx,
            Arc::new(TypeSafe::new(Some("k".into()), &url).unwrap()),
        )
        .unwrap();
        sql(&ctx, "SET decisions.on_error = 'null'")
            .await
            .unwrap()
            .collect()
            .await
            .unwrap();
        let batches = sql(&ctx, "SELECT noul('x', 'Q?')")
            .await
            .unwrap()
            .collect()
            .await
            .unwrap();
        assert!(
            batches[0].column(0).is_null(0),
            "{label}: expected recoverable SQL NULL"
        );
        server.abort();
    }

    // 2. GPT High #1 + whitespace hardening: explicit fatal `error.status` beats
    // `error.code = "moderation"`, and whitespace-only `reasons`/`flagged_input` stays fatal.
    for (label, body) in [
        (
            "mod_code_plus_perm_denied",
            r#"{"error":{"code":"moderation","status":"PERMISSION_DENIED"}}"#,
        ),
        (
            "mod_code_plus_account_disabled",
            r#"{"error":{"code":"moderation","status":"ACCOUNT_DISABLED"}}"#,
        ),
        (
            "whitespace_only_moderation",
            r#"{"error":{"code":403,"metadata":{"reasons":["  ",""],"flagged_input":" \t\n "}}}"#,
        ),
    ] {
        let app = Router::new().route(
            "/v1/systemone",
            post(move || async move { (StatusCode::FORBIDDEN, body) }),
        );
        let (url, server) = serve(app).await;
        let ctx = datafusion::prelude::SessionContext::new();
        register(
            &ctx,
            Arc::new(TypeSafe::new(Some("k".into()), &url).unwrap()),
        )
        .unwrap();
        sql(&ctx, "SET decisions.on_error = 'null'")
            .await
            .unwrap()
            .collect()
            .await
            .unwrap();
        let err = sql(&ctx, "SELECT noul('x', 'Q?')")
            .await
            .unwrap()
            .collect()
            .await
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("403"),
            "{label}: expected fatal 403, got: {err}"
        );
        server.abort();
    }

    // 3. GPT Medium #3 + Claude Low #2 & #4: genuinely >1 MiB truncated error bodies preserve
    // codes when the exact 1 MiB cut splits `1e3` at `1e` or `true` at `tr`.
    for (label, body, expected_cut_suffix) in [
        (
            "trunc_split_exp",
            format!(
                r#"{{"detail":{{"code":"max_tokens_exceeded","pad":"{}","n":1e3}}}}"#,
                "a".repeat(1_048_521)
            ),
            b"1e".as_slice(),
        ),
        (
            "trunc_split_bool",
            format!(
                r#"{{"detail":{{"code":"max_tokens_exceeded","pad":"{}","ok":true}}}}"#,
                "a".repeat(1_048_520)
            ),
            b"tr".as_slice(),
        ),
    ] {
        assert!(
            body.len() > 1_048_576,
            "{label}: test body ({}) must exceed 1 MiB cap",
            body.len()
        );
        assert!(
            body.as_bytes()[..1_048_576].ends_with(expected_cut_suffix),
            "{label}: 1 MiB cut did not land on expected primitive prefix"
        );
        let body = Arc::new(body);
        let body_c = body.clone();
        let app = Router::new().route(
            "/v1/systemone",
            post(move || {
                let b = body_c.as_ref().clone();
                async move { (StatusCode::BAD_REQUEST, b) }
            }),
        );
        let (url, server) = serve(app).await;
        let ctx = datafusion::prelude::SessionContext::new();
        register(
            &ctx,
            Arc::new(TypeSafe::new(Some("k".into()), &url).unwrap()),
        )
        .unwrap();
        sql(&ctx, "SET decisions.on_error = 'null'")
            .await
            .unwrap()
            .collect()
            .await
            .unwrap();
        let batches = sql(&ctx, "SELECT noul('x', 'Q?')")
            .await
            .unwrap()
            .collect()
            .await
            .unwrap();
        assert!(
            batches[0].column(0).is_null(0),
            "{label}: truncated primitive split must keep max_tokens_exceeded recoverable"
        );
        server.abort();
    }

    // Malformed >1 MiB truncated 403 bodies (including malformed unclosed containers,
    // trailing commas, and invalid `1.e2`) must NOT classify as recoverable moderation.
    for (label, bad_prefix) in [
        (
            "trunc_garbage_key",
            r#"{"error":{"metadata":{"reasons":["x"]}}, garbage"#,
        ),
        (
            "trunc_missing_colon",
            r#"{"error":{"metadata":{"reasons":["x"]}}, "a" garbage"#,
        ),
        (
            "trunc_trailing_garbage",
            r#"{"error":{"metadata":{"reasons":["x"]}}} trailing garbage"#,
        ),
        (
            "trunc_malformed_array",
            r#"{"error":{"code":"moderation"},"extra":[oops,"#,
        ),
        (
            "trunc_malformed_object",
            r#"{"error":{"metadata":{"reasons":["x"]}},"z":{garbage"#,
        ),
        (
            "trunc_trailing_comma",
            r#"{"error":{"code":"moderation"},}"#,
        ),
        (
            "trunc_invalid_dot_exp",
            r#"{"error":{"code":"moderation"},"x":1.e2"#,
        ),
    ] {
        let body = Arc::new(format!("{bad_prefix}{}", " ".repeat(1_100_000)));
        let body_c = body.clone();
        let app = Router::new().route(
            "/v1/systemone",
            post(move || {
                let b = body_c.as_ref().clone();
                async move { (StatusCode::FORBIDDEN, b) }
            }),
        );
        let (url, server) = serve(app).await;
        let ctx = datafusion::prelude::SessionContext::new();
        register(
            &ctx,
            Arc::new(TypeSafe::new(Some("k".into()), &url).unwrap()),
        )
        .unwrap();
        sql(&ctx, "SET decisions.on_error = 'null'")
            .await
            .unwrap()
            .collect()
            .await
            .unwrap();
        let err = sql(&ctx, "SELECT noul('x', 'Q?')")
            .await
            .unwrap()
            .collect()
            .await
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("403"),
            "{label}: malformed truncated 403 must stay fatal, got: {err}"
        );
        server.abort();
    }

    // 4. Claude Nit #3 & #5: >1 MiB truncated 422 preserves clean validation summary.
    let big_422 = Arc::new(format!(
        r#"{{"detail":[{{"type":"string_too_long","loc":["body","state"],"input":"{}"}}]}}"#,
        "z".repeat(1_100_000)
    ));
    let big_422_c = big_422.clone();
    let app_422 = Router::new().route(
        "/v1/systemone",
        post(move || {
            let b = big_422_c.as_ref().clone();
            async move { (StatusCode::UNPROCESSABLE_ENTITY, b) }
        }),
    );
    let (u422, s422) = serve(app_422).await;
    let ctx422 = datafusion::prelude::SessionContext::new();
    register(
        &ctx422,
        Arc::new(TypeSafe::new(Some("k".into()), &u422).unwrap()),
    )
    .unwrap();
    let err = sql(&ctx422, "SELECT noul('x', 'Q?')")
        .await
        .unwrap()
        .collect()
        .await
        .unwrap_err()
        .to_string();
    assert!(
        err.contains("at body.state (string_too_long)") && !err.contains("validation validation"),
        "truncated 422 should preserve clean validation summary, got: {err}"
    );
    s422.abort();

    // 5. Round 11 symmetric signal precedence table across error.code, error.status, detail.code.
    for (label, status, body, expect_recoverable) in [
        (
            "fatal_code_beats_mod_status",
            StatusCode::FORBIDDEN,
            r#"{"error":{"code":"ACCOUNT_DISABLED","status":"moderation"}}"#,
            false,
        ),
        (
            "fatal_detail_beats_mod_code",
            StatusCode::FORBIDDEN,
            r#"{"error":{"code":"moderation"},"detail":{"code":"ACCOUNT_DISABLED"}}"#,
            false,
        ),
        (
            "surrogate_status_beats_inferred_mod",
            StatusCode::FORBIDDEN,
            r#"{"error":{"status":"DENIED\ud83d","metadata":{"reasons":["hate"]}}}"#,
            false,
        ),
        (
            "safety_beats_neutral_invalid_arg",
            StatusCode::BAD_REQUEST,
            r#"{"error":{"code":"safety","status":"INVALID_ARGUMENT"}}"#,
            true,
        ),
        (
            "max_tokens_detail_beats_neutral_invalid_arg",
            StatusCode::BAD_REQUEST,
            r#"{"error":{"code":400,"status":"INVALID_ARGUMENT"},"detail":{"code":"max_tokens_exceeded"}}"#,
            true,
        ),
        (
            "neutral_invalid_arg_alone_is_fatal",
            StatusCode::BAD_REQUEST,
            r#"{"error":{"code":400,"status":"INVALID_ARGUMENT"}}"#,
            false,
        ),
    ] {
        let app = Router::new().route("/v1/systemone", post(move || async move { (status, body) }));
        let (url, server) = serve(app).await;
        let ctx = datafusion::prelude::SessionContext::new();
        register(
            &ctx,
            Arc::new(TypeSafe::new(Some("k".into()), &url).unwrap()),
        )
        .unwrap();
        sql(&ctx, "SET decisions.on_error = 'null'")
            .await
            .unwrap()
            .collect()
            .await
            .unwrap();
        let res = sql(&ctx, "SELECT noul('x', 'Q?')")
            .await
            .unwrap()
            .collect()
            .await;
        if expect_recoverable {
            let batches = res.unwrap_or_else(|e| panic!("{label}: expected NULL, got {e}"));
            assert!(batches[0].column(0).is_null(0), "{label}");
        } else {
            assert!(
                res.is_err(),
                "{label}: expected fatal error under null policy"
            );
        }
        server.abort();
    }
}

#[tokio::test]
async fn round12_google_api_key_invalid_details_lowercase_codes_duplicate_keys_and_truncated_status(
) {
    // 1. Claude #1: Google HTTP 400 with `error.details[].reason = "API_KEY_INVALID"`
    // produces an actionable authentication error naming `GEMINI_API_KEY`.
    let google_key_app = Router::new().route(
        "/v1beta/decisions",
        post(|| async move {
            (
                StatusCode::BAD_REQUEST,
                r#"{"error":{"code":400,"message":"API key not valid.","status":"INVALID_ARGUMENT","details":[{"@type":"type.googleapis.com/google.rpc.ErrorInfo","reason":"API_KEY_INVALID","domain":"googleapis.com"}]}}"#,
            )
        }),
    );
    let (gk_url, gk_server) = serve(google_key_app).await;
    let gk_ctx = datafusion::prelude::SessionContext::new();
    register(
        &gk_ctx,
        Arc::new(Google::new(Some("bad-key".into()), &gk_url).unwrap()),
    )
    .unwrap();
    sql(&gk_ctx, "SET decisions.on_error = 'null'")
        .await
        .unwrap()
        .collect()
        .await
        .unwrap();
    let err = sql(&gk_ctx, "SELECT noul('x', 'Q?')")
        .await
        .unwrap()
        .collect()
        .await
        .unwrap_err()
        .to_string();
    assert!(
        err.contains("API_KEY_INVALID") && err.contains("GEMINI_API_KEY"),
        "Google invalid API key 400 must mention API_KEY_INVALID and GEMINI_API_KEY, got: {err}"
    );
    gk_server.abort();

    // 2. Claude #3: Google lowercase blocked-content codes (`recitation`, `language`, `spii`)
    // are recoverable under `on_error = 'null'`, while `failed_precondition` stays fatal with
    // clear account/billing/region guidance.
    for (label, body, expect_recoverable, expected_substr) in [
        ("recitation", r#"{"error":{"code":"recitation"}}"#, true, ""),
        ("language", r#"{"error":{"code":"language"}}"#, true, ""),
        ("spii", r#"{"error":{"code":"spii"}}"#, true, ""),
        (
            "failed_precondition",
            r#"{"error":{"code":"failed_precondition"}}"#,
            false,
            "precondition",
        ),
    ] {
        let app = Router::new().route(
            "/v1beta/decisions",
            post(move || async move { (StatusCode::BAD_REQUEST, body) }),
        );
        let (url, server) = serve(app).await;
        let ctx = datafusion::prelude::SessionContext::new();
        register(&ctx, Arc::new(Google::new(Some("k".into()), &url).unwrap())).unwrap();
        sql(&ctx, "SET decisions.on_error = 'null'")
            .await
            .unwrap()
            .collect()
            .await
            .unwrap();
        let res = sql(&ctx, "SELECT noul('x', 'Q?')")
            .await
            .unwrap()
            .collect()
            .await;
        if expect_recoverable {
            let batches = res.unwrap_or_else(|e| panic!("{label}: expected NULL, got {e}"));
            assert!(batches[0].column(0).is_null(0), "{label}");
        } else {
            let err = res.unwrap_err().to_string();
            assert!(
                err.contains(expected_substr),
                "{label}: expected '{expected_substr}', got: {err}"
            );
        }
        server.abort();
    }

    // 3. GPT Medium #1 & Low #2:
    //    - Truncated explicit `"status": "PERMISSION_DENIED` (cut before closing quote at 1 MiB)
    //      fails closed as fatal 403 even when `"code": "moderation"` appeared earlier.
    //    - Duplicate signal keys (`code` / `error`) preserve fatal-first precedence in any order.
    let trunc_status_body = format!(
        r#"{{"error":{{"code":"moderation","pad":"{}","status":"PERMISSION_DENIED"}}}}"#,
        "a".repeat(1_048_520)
    );
    assert!(trunc_status_body.len() > 1_048_576);
    assert!(
        trunc_status_body.as_bytes()[..1_048_576].ends_with(b"\"status\":\"PERMISS"),
        "expected cut inside status string, got suffix: {:?}",
        &trunc_status_body[1_048_540..1_048_576]
    );

    for (label, body) in [
        ("truncated_fatal_status", trunc_status_body),
        (
            "dup_code_fatal_first",
            r#"{"error":{"code":"PERMISSION_DENIED","code":"moderation"}}"#.to_owned(),
        ),
        (
            "dup_code_mod_first",
            r#"{"error":{"code":"moderation","code":"PERMISSION_DENIED"}}"#.to_owned(),
        ),
        (
            "dup_error_container_fatal_first",
            r#"{"error":{"code":"PERMISSION_DENIED"},"error":{"code":"moderation"}}"#.to_owned(),
        ),
        (
            "dup_error_container_mod_first",
            r#"{"error":{"code":"moderation"},"error":{"code":"PERMISSION_DENIED"}}"#.to_owned(),
        ),
        (
            "dup_status_fatal_first",
            r#"{"error":{"status":"PERMISSION_DENIED","status":"moderation"}}"#.to_owned(),
        ),
        (
            "dup_status_mod_first",
            r#"{"error":{"status":"moderation","status":"PERMISSION_DENIED"}}"#.to_owned(),
        ),
        (
            "dup_detail_fatal_first",
            r#"{"detail":{"code":"PERMISSION_DENIED"},"detail":{"code":"moderation"}}"#.to_owned(),
        ),
        (
            "dup_detail_mod_first",
            r#"{"detail":{"code":"moderation"},"detail":{"code":"PERMISSION_DENIED"}}"#.to_owned(),
        ),
    ] {
        let body = Arc::new(body);
        let body_c = body.clone();
        let app = Router::new().route(
            "/v1/systemone",
            post(move || {
                let b = body_c.as_ref().clone();
                async move { (StatusCode::FORBIDDEN, b) }
            }),
        );
        let (url, server) = serve(app).await;
        let ctx = datafusion::prelude::SessionContext::new();
        register(
            &ctx,
            Arc::new(TypeSafe::new(Some("k".into()), &url).unwrap()),
        )
        .unwrap();
        sql(&ctx, "SET decisions.on_error = 'null'")
            .await
            .unwrap()
            .collect()
            .await
            .unwrap();
        let err = sql(&ctx, "SELECT noul('x', 'Q?')")
            .await
            .unwrap()
            .collect()
            .await
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("403"),
            "{label}: must remain fatal 403 under null policy, got: {err}"
        );
        server.abort();
    }
}

#[tokio::test]
async fn round13_openrouter_524_google_free_tier_lowercase_codes_openrouter_metadata_and_dup_prompt_feedback(
) {
    use std::sync::atomic::{AtomicUsize, Ordering};

    // 1. Claude Medium #1: OpenRouter HTTP 524 edge timeout is retried (4 attempts) and
    // returns SQL NULL under `on_error = 'null'`, and reports "upstream request timed out" under `fail`.
    let hits = Arc::new(AtomicUsize::new(0));
    let hits_c = hits.clone();
    let app_524 = Router::new().route(
        "/api/v1/decisions",
        post(move || {
            let hits_c = hits_c.clone();
            async move {
                hits_c.fetch_add(1, Ordering::SeqCst);
                StatusCode::from_u16(524).unwrap()
            }
        }),
    );
    let (url_524, server_524) = serve(app_524).await;
    let ctx_524 = datafusion::prelude::SessionContext::new();
    register(
        &ctx_524,
        Arc::new(OpenRouter::new(Some("k".into()), &url_524).unwrap()),
    )
    .unwrap();
    let err = sql(&ctx_524, "SELECT noul('x', 'Q?')")
        .await
        .unwrap()
        .collect()
        .await
        .unwrap_err()
        .to_string();
    assert!(
        err.contains("524") && err.contains("upstream request timed out"),
        "524 fail message: {err}"
    );
    assert_eq!(hits.load(Ordering::SeqCst), 4);
    hits.store(0, Ordering::SeqCst);
    sql(&ctx_524, "SET decisions.on_error = 'null'")
        .await
        .unwrap()
        .collect()
        .await
        .unwrap();
    let batches = sql(&ctx_524, "SELECT noul('x', 'Q?')")
        .await
        .unwrap()
        .collect()
        .await
        .unwrap();
    assert!(batches[0].column(0).is_null(0));
    assert_eq!(hits.load(Ordering::SeqCst), 4);
    server_524.abort();

    // 2. GPT Medium #1 + Claude Low #2: Google 403 PERMISSION_DENIED with
    // `details[].reason = "FREE_TIER_VERIFICATION_REQUIRED"` reports specific verification guidance.
    let ft_app = Router::new().route(
        "/v1beta/decisions",
        post(|| async move {
            (
                StatusCode::FORBIDDEN,
                r#"{"error":{"code":403,"status":"PERMISSION_DENIED","details":[{"reason":"FREE_TIER_VERIFICATION_REQUIRED"}]}}"#,
            )
        }),
    );
    let (ft_url, ft_server) = serve(ft_app).await;
    let ft_ctx = datafusion::prelude::SessionContext::new();
    register(
        &ft_ctx,
        Arc::new(Google::new(Some("k".into()), &ft_url).unwrap()),
    )
    .unwrap();
    let err = sql(&ft_ctx, "SELECT noul('x', 'Q?')")
        .await
        .unwrap()
        .collect()
        .await
        .unwrap_err()
        .to_string();
    assert!(
        err.contains("FREE_TIER_VERIFICATION_REQUIRED")
            && err.contains("account requires verification"),
        "expected FREE_TIER_VERIFICATION_REQUIRED guidance, got: {err}"
    );
    ft_server.abort();

    // 3. GPT Low #3: truncated `details[].reason` after `code: "moderation"` fails closed (fatal 403).
    let trunc_reason_body = format!(
        r#"{{"error":{{"code":"moderation","pad":"{}","details":[{{"reason":"API_KEY_INVALID"}}]}}}}"#,
        "a".repeat(1_048_510)
    );
    assert!(trunc_reason_body.len() > 1_048_576);
    assert!(
        trunc_reason_body.as_bytes()[..1_048_576].ends_with(b"\"reason\":\"API_K"),
        "unexpected cut: {:?}",
        &trunc_reason_body[1_048_540..1_048_576]
    );
    let trunc_reason_body = Arc::new(trunc_reason_body);
    let tr_c = trunc_reason_body.clone();
    let tr_app = Router::new().route(
        "/v1/systemone",
        post(move || {
            let b = tr_c.as_ref().clone();
            async move { (StatusCode::FORBIDDEN, b) }
        }),
    );
    let (tr_url, tr_server) = serve(tr_app).await;
    let tr_ctx = datafusion::prelude::SessionContext::new();
    register(
        &tr_ctx,
        Arc::new(TypeSafe::new(Some("k".into()), &tr_url).unwrap()),
    )
    .unwrap();
    sql(&tr_ctx, "SET decisions.on_error = 'null'")
        .await
        .unwrap()
        .collect()
        .await
        .unwrap();
    assert!(sql(&tr_ctx, "SELECT noul('x', 'Q?')")
        .await
        .unwrap()
        .collect()
        .await
        .is_err());
    tr_server.abort();

    // 4. GPT Medium #2: duplicate `prompt_feedback` cannot bypass blocking in `decisions()` or `noul()`.
    let dup_pf_app = Router::new().route(
        "/v1/systemone",
        post(|| async move {
            r#"{"prompt_feedback":{"block_reason":"safety"},"prompt_feedback":{},"answers":{"q0":{"type":"noul","noul":0.5}}}"#
        }),
    );
    let (pf_url, pf_server) = serve(dup_pf_app).await;
    let pf_ctx = datafusion::prelude::SessionContext::new();
    register(
        &pf_ctx,
        Arc::new(TypeSafe::new(Some("k".into()), &pf_url).unwrap()),
    )
    .unwrap();
    for query in [
        r#"SELECT decisions('x', '{"q0":{"type":"noul","instructions":"Q?"}}')"#,
        "SELECT noul('x', 'Q?')",
    ] {
        let err = sql(&pf_ctx, query)
            .await
            .unwrap()
            .collect()
            .await
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("blocked") && err.contains("safety"),
            "duplicate prompt_feedback must block on {query}, got: {err}"
        );
    }
    pf_server.abort();

    // 5. Claude Low #3, #4, #5: accurate messages for language/recitation/spii, Google lowercase
    // codes, and OpenRouter `metadata.error_type` / `metadata.limit_source`.
    for (label, status, body, expect_recoverable, expected_substr) in [
        (
            "language_msg",
            StatusCode::BAD_REQUEST,
            r#"{"error":{"code":"language"}}"#,
            true,
            "unsupported language",
        ),
        (
            "recitation_msg",
            StatusCode::BAD_REQUEST,
            r#"{"error":{"code":"recitation"}}"#,
            true,
            "recitation",
        ),
        (
            "spii_msg",
            StatusCode::BAD_REQUEST,
            r#"{"error":{"code":"spii"}}"#,
            true,
            "SPII",
        ),
        (
            "quota_exceeded",
            StatusCode::TOO_MANY_REQUESTS,
            r#"{"error":{"code":"quota_exceeded"}}"#,
            true,
            "quota exceeded",
        ),
        (
            "rate_limit_exceeded",
            StatusCode::TOO_MANY_REQUESTS,
            r#"{"error":{"code":"rate_limit_exceeded"}}"#,
            true,
            "rate limit exceeded",
        ),
        (
            "or_error_type_policy",
            StatusCode::FORBIDDEN,
            r#"{"error":{"code":403,"metadata":{"error_type":"content_policy_violation"}}}"#,
            true,
            "content safety policy",
        ),
        (
            "or_error_type_ctx_len",
            StatusCode::BAD_REQUEST,
            r#"{"error":{"code":400,"metadata":{"error_type":"context_length_exceeded"}}}"#,
            true,
            "context length",
        ),
        (
            "or_limit_source_guardrail",
            StatusCode::FORBIDDEN,
            r#"{"error":{"code":403,"metadata":{"limit_source":"openrouter_guardrail_budget"}}}"#,
            false,
            "guardrail budget",
        ),
    ] {
        let app = Router::new().route(
            "/api/v1/decisions",
            post(move || async move { (status, body) }),
        );
        let (url, server) = serve(app).await;
        let ctx = datafusion::prelude::SessionContext::new();
        register(
            &ctx,
            Arc::new(
                OpenRouter::new(Some("k".into()), &url)
                    .unwrap()
                    .with_retry_statuses(vec![])
                    .unwrap(),
            ),
        )
        .unwrap();
        let err = sql(&ctx, "SELECT noul('x', 'Q?')")
            .await
            .unwrap()
            .collect()
            .await
            .unwrap_err()
            .to_string();
        assert!(
            err.contains(expected_substr),
            "{label}: expected '{expected_substr}', got: {err}"
        );
        sql(&ctx, "SET decisions.on_error = 'null'")
            .await
            .unwrap()
            .collect()
            .await
            .unwrap();
        let res = sql(&ctx, "SELECT noul('x', 'Q?')")
            .await
            .unwrap()
            .collect()
            .await;
        if expect_recoverable {
            assert!(res.unwrap()[0].column(0).is_null(0), "{label}");
        } else {
            assert!(res.is_err(), "{label}: expected fatal under null policy");
        }
        server.abort();
    }
}

#[tokio::test]
async fn round14_dup_answers_ninth_detail_limit_source_refusal_402_in_flight_and_embedded_200_error(
) {
    use std::sync::atomic::{AtomicUsize, Ordering};

    // 1. GPT High #1: duplicate `type`, `q0`, and `answers` keys cannot bypass typed refusal/validation.
    for (label, body, expected_substr) in [
        (
            "dup_type_refusal",
            r#"{"answers":{"q0":{"type":"refusal","type":"noul","noul":0.9}}}"#,
            "refused question 'q0'",
        ),
        (
            "dup_q0",
            r#"{"answers":{"q0":{"type":"refusal"},"q0":{"type":"noul","noul":0.9}}}"#,
            "duplicate answers.q0",
        ),
        (
            "dup_answers",
            r#"{"answers":{"q0":{"type":"refusal"}},"answers":{"q0":{"type":"noul","noul":0.9}}}"#,
            "duplicate answers",
        ),
    ] {
        let app = Router::new().route("/v1/systemone", post(move || async move { body }));
        let (url, server) = serve(app).await;
        let ctx = datafusion::prelude::SessionContext::new();
        register(
            &ctx,
            Arc::new(TypeSafe::new(Some("k".into()), &url).unwrap()),
        )
        .unwrap();
        let err = sql(&ctx, "SELECT noul('x', 'Q?')")
            .await
            .unwrap()
            .collect()
            .await
            .unwrap_err()
            .to_string();
        assert!(
            err.contains(expected_substr),
            "{label}: expected '{expected_substr}', got: {err}"
        );
        server.abort();
    }

    // 2. GPT Medium #2 & #3 + Claude Medium #1 & #2 + Claude Low #4 & #6:
    //    - 9th element in `error.details[]` (`API_KEY_INVALID`) stays fatal over `code: "moderation"`.
    //    - `limit_source: "moderation"` cannot downgrade `permission_denied` to recoverable.
    //    - `error_type: "refusal"` (403), `string_too_long` (400), `image_prohibited_content` (400) are recoverable.
    //    - Real OpenRouter `limit_source` values (`openrouter_key_limit`, `openrouter_workspace_budget`,
    //      `openrouter_credits`, `openrouter_guardrail_rate_limit`, `openrouter_new_account`) give accurate messages.
    //    - `code: "invalid_request"` + `details[].reason: "API_KEY_INVALID"` upgrades to `API_KEY_INVALID`.
    for (label, status, body, expect_recoverable, expected_substr) in [
        (
            "ninth_detail_api_key_invalid",
            StatusCode::FORBIDDEN,
            r#"{"error":{"code":"moderation","details":[{},{},{},{},{},{},{},{},{"reason":"API_KEY_INVALID"}]}}"#,
            false,
            "API_KEY_INVALID",
        ),
        (
            "bogus_limit_source_moderation_ignored",
            StatusCode::FORBIDDEN,
            r#"{"error":{"code":"permission_denied","metadata":{"limit_source":"moderation"}}}"#,
            false,
            "permission_denied",
        ),
        (
            "or_error_type_refusal",
            StatusCode::FORBIDDEN,
            r#"{"error":{"code":403,"metadata":{"error_type":"refusal"}}}"#,
            true,
            "refused request",
        ),
        (
            "string_too_long_400",
            StatusCode::BAD_REQUEST,
            r#"{"error":{"code":"string_too_long"}}"#,
            true,
            "context length or size limit",
        ),
        (
            "image_prohibited_content_400",
            StatusCode::BAD_REQUEST,
            r#"{"error":{"code":"image_prohibited_content"}}"#,
            true,
            "content safety policy",
        ),
        (
            "or_key_limit_403",
            StatusCode::FORBIDDEN,
            r#"{"error":{"code":403,"metadata":{"limit_source":"openrouter_key_limit"}}}"#,
            false,
            "openrouter_key_limit",
        ),
        (
            "or_workspace_budget_403",
            StatusCode::FORBIDDEN,
            r#"{"error":{"code":403,"metadata":{"limit_source":"openrouter_workspace_budget"}}}"#,
            false,
            "openrouter_workspace_budget",
        ),
        (
            "or_credits_402",
            StatusCode::PAYMENT_REQUIRED,
            r#"{"error":{"code":402,"metadata":{"limit_source":"openrouter_credits"}}}"#,
            false,
            "openrouter_credits",
        ),
        (
            "or_guardrail_rate_limit_429",
            StatusCode::TOO_MANY_REQUESTS,
            r#"{"error":{"code":"rate_limit_exceeded","metadata":{"limit_source":"openrouter_guardrail_rate_limit"}}}"#,
            true,
            "openrouter_guardrail_rate_limit",
        ),
        (
            "invalid_request_code_upgraded_by_api_key_invalid",
            StatusCode::BAD_REQUEST,
            r#"{"error":{"code":"invalid_request","details":[{"reason":"API_KEY_INVALID"}]}}"#,
            false,
            "API_KEY_INVALID",
        ),
    ] {
        let app = Router::new().route(
            "/api/v1/decisions",
            post(move || async move { (status, body) }),
        );
        let (url, server) = serve(app).await;
        let ctx = datafusion::prelude::SessionContext::new();
        register(
            &ctx,
            Arc::new(
                OpenRouter::new(Some("k".into()), &url)
                    .unwrap()
                    .with_retry_statuses(vec![])
                    .unwrap(),
            ),
        )
        .unwrap();
        let err = sql(&ctx, "SELECT noul('x', 'Q?')")
            .await
            .unwrap()
            .collect()
            .await
            .unwrap_err()
            .to_string();
        assert!(
            err.contains(expected_substr),
            "{label}: expected '{expected_substr}', got: {err}"
        );
        sql(&ctx, "SET decisions.on_error = 'null'")
            .await
            .unwrap()
            .collect()
            .await
            .unwrap();
        let res = sql(&ctx, "SELECT noul('x', 'Q?')")
            .await
            .unwrap()
            .collect()
            .await;
        if expect_recoverable {
            assert!(res.unwrap()[0].column(0).is_null(0), "{label}");
        } else {
            assert!(res.is_err(), "{label}: expected fatal under null policy");
        }
        server.abort();
    }

    // 3. Claude Low #3: OpenRouter transient 402 `openrouter_in_flight_budget` with Retry-After
    // is retried and succeeds when the retry returns 200; normal 402 credits stays immediately fatal.
    let attempts = Arc::new(AtomicUsize::new(0));
    let attempts_c = attempts.clone();
    let app_402 = Router::new().route(
        "/api/v1/decisions",
        post(move || {
            let attempts_c = attempts_c.clone();
            async move {
                if attempts_c.fetch_add(1, Ordering::SeqCst) == 0 {
                    axum::response::Response::builder()
                        .status(StatusCode::PAYMENT_REQUIRED)
                        .header("retry-after", "0")
                        .body(axum::body::Body::from(
                            r#"{"error":{"code":402,"metadata":{"limit_source":"openrouter_in_flight_budget"}}}"#,
                        ))
                        .unwrap()
                } else {
                    axum::response::Response::builder()
                        .status(StatusCode::OK)
                        .body(axum::body::Body::from(
                            r#"{"answers":{"q0":{"type":"noul","noul":0.8}}}"#,
                        ))
                        .unwrap()
                }
            }
        }),
    );
    let (u402, s402) = serve(app_402).await;
    let ctx402 = datafusion::prelude::SessionContext::new();
    register(
        &ctx402,
        Arc::new(OpenRouter::new(Some("k".into()), &u402).unwrap()),
    )
    .unwrap();
    let batches = sql(&ctx402, "SELECT noul('x', 'Q?')")
        .await
        .unwrap()
        .collect()
        .await
        .unwrap();
    assert_eq!(attempts.load(Ordering::SeqCst), 2);
    assert_eq!(
        batches[0]
            .column(0)
            .as_any()
            .downcast_ref::<arrow::array::Float64Array>()
            .unwrap()
            .value(0),
        0.8
    );
    s402.abort();

    // 4. Claude Low #5: HTTP 200 body containing only an `error` object is classified properly
    // in typed wrappers (embedded 401 stays fatal under `on_error = 'null'`, naming OPENROUTER_API_KEY).
    let emb_app = Router::new().route(
        "/api/v1/decisions",
        post(|| async move { r#"{"error":{"code":401,"message":"Invalid key"}}"# }),
    );
    let (eu, es) = serve(emb_app).await;
    let ectx = datafusion::prelude::SessionContext::new();
    register(
        &ectx,
        Arc::new(OpenRouter::new(Some("k".into()), &eu).unwrap()),
    )
    .unwrap();
    sql(&ectx, "SET decisions.on_error = 'null'")
        .await
        .unwrap()
        .collect()
        .await
        .unwrap();
    let err = sql(&ectx, "SELECT noul('x', 'Q?')")
        .await
        .unwrap()
        .collect()
        .await
        .unwrap_err()
        .to_string();
    assert!(
        err.contains("401") && err.contains("OPENROUTER_API_KEY"),
        "embedded HTTP 200 error 401 must remain fatal and name OPENROUTER_API_KEY, got: {err}"
    );
    es.abort();
}

#[tokio::test]
async fn round15_embedded_200_errors_non_string_type_and_custom_retry_402() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    // 1. Embedded HTTP 200 error objects: string auth codes, answers:null/{}, duplicate 500+401
    // stay fatal 401 under `on_error = 'null'`; `"error": null` reports missing answers.q0.
    for (label, body) in [
        ("str_auth_code", r#"{"error":{"code":"authentication"}}"#),
        (
            "str_unauth_status",
            r#"{"error":{"status":"UNAUTHENTICATED"}}"#,
        ),
        (
            "answers_null_with_401",
            r#"{"answers":null,"error":{"code":401}}"#,
        ),
        (
            "answers_empty_with_401",
            r#"{"answers":{},"error":{"code":401}}"#,
        ),
        ("dup_500_401_codes", r#"{"error":{"code":500,"code":401}}"#),
        (
            "dup_500_401_objs",
            r#"{"error":{"code":500},"error":{"code":401}}"#,
        ),
    ] {
        let app = Router::new().route("/api/v1/decisions", post(move || async move { body }));
        let (url, server) = serve(app).await;
        let ctx = datafusion::prelude::SessionContext::new();
        register(
            &ctx,
            Arc::new(OpenRouter::new(Some("k".into()), &url).unwrap()),
        )
        .unwrap();
        sql(&ctx, "SET decisions.on_error = 'null'")
            .await
            .unwrap()
            .collect()
            .await
            .unwrap();
        let err = sql(&ctx, "SELECT noul('x', 'Q?')")
            .await
            .unwrap()
            .collect()
            .await
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("401") && err.contains("OPENROUTER_API_KEY"),
            "{label}: expected fatal 401 naming OPENROUTER_API_KEY, got: {err}"
        );
        server.abort();
    }

    let null_err_app = Router::new().route(
        "/api/v1/decisions",
        post(|| async move { r#"{"error":null}"# }),
    );
    let (nu, ns) = serve(null_err_app).await;
    let nctx = datafusion::prelude::SessionContext::new();
    register(
        &nctx,
        Arc::new(OpenRouter::new(Some("k".into()), &nu).unwrap()),
    )
    .unwrap();
    let err = sql(&nctx, "SELECT noul('x', 'Q?')")
        .await
        .unwrap()
        .collect()
        .await
        .unwrap_err()
        .to_string();
    assert!(
        err.contains("missing answers.q0"),
        "error:null should report missing answers.q0, got: {err}"
    );
    ns.abort();

    // 2. Non-string and lone-surrogate `answers.q0.type` values fail closed.
    for (label, body) in [
        (
            "numeric_type",
            r#"{"answers":{"q0":{"type":123,"noul":0.5}}}"#,
        ),
        (
            "null_type",
            r#"{"answers":{"q0":{"type":null,"noul":0.5}}}"#,
        ),
        (
            "surrogate_type",
            r#"{"answers":{"q0":{"type":"refusal\ud83d","noul":0.5}}}"#,
        ),
    ] {
        let app = Router::new().route("/v1/systemone", post(move || async move { body }));
        let (url, server) = serve(app).await;
        let ctx = datafusion::prelude::SessionContext::new();
        register(
            &ctx,
            Arc::new(TypeSafe::new(Some("k".into()), &url).unwrap()),
        )
        .unwrap();
        let err = sql(&ctx, "SELECT noul('x', 'Q?')")
            .await
            .unwrap()
            .collect()
            .await
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("unexpected answer type"),
            "{label}: expected unexpected answer type error, got: {err}"
        );
        server.abort();
    }

    // 3. Explicit `.with_retry_statuses(vec![])` strictly disables transient 402 auto-retry.
    let hits = Arc::new(AtomicUsize::new(0));
    let hits_c = hits.clone();
    let app_402 = Router::new().route(
        "/api/v1/decisions",
        post(move || {
            let hits_c = hits_c.clone();
            async move {
                hits_c.fetch_add(1, Ordering::SeqCst);
                axum::response::Response::builder()
                    .status(StatusCode::PAYMENT_REQUIRED)
                    .header("retry-after", "0")
                    .body(axum::body::Body::from(
                        r#"{"error":{"code":402,"metadata":{"limit_source":"openrouter_in_flight_budget"}}}"#,
                    ))
                    .unwrap()
            }
        }),
    );
    let (u402, s402) = serve(app_402).await;
    let ctx402 = datafusion::prelude::SessionContext::new();
    register(
        &ctx402,
        Arc::new(
            OpenRouter::new(Some("k".into()), &u402)
                .unwrap()
                .with_retry_statuses(vec![])
                .unwrap(),
        ),
    )
    .unwrap();
    let _ = sql(&ctx402, "SELECT noul('x', 'Q?')")
        .await
        .unwrap()
        .collect()
        .await;
    assert_eq!(
        hits.load(Ordering::SeqCst),
        1,
        "with_retry_statuses(vec![]) must disable transient 402 auto-retry"
    );
    s402.abort();
}

#[tokio::test]
async fn round16_embedded_200_candidates_null_q0_and_truncated_before_colon() {
    // 1. Embedded HTTP 200 error candidates: conditional-fatal before 401, 500 + fatal string,
    // string-only INVALID_ARGUMENT, and non-object `answers.q0: null` all remain fatal under `null`.
    for (label, body, expected_status) in [
        (
            "403_mod_before_401",
            r#"{"error":{"code":403,"metadata":{"reasons":["violence"]}},"error":{"code":401}}"#,
            "401",
        ),
        (
            "400_safety_before_401",
            r#"{"error":{"code":400,"code":401,"status":"safety"}}"#,
            "401",
        ),
        (
            "402_in_flight_before_401",
            r#"{"error":{"code":402,"code":401,"metadata":{"limit_source":"openrouter_in_flight_budget"}}}"#,
            "401",
        ),
        (
            "500_plus_unauthenticated",
            r#"{"error":{"code":500,"status":"UNAUTHENTICATED"}}"#,
            "401",
        ),
        (
            "500_plus_api_key_invalid",
            r#"{"error":{"code":500,"details":[{"reason":"API_KEY_INVALID"}]}}"#,
            "401",
        ),
        (
            "string_only_invalid_argument",
            r#"{"error":{"status":"INVALID_ARGUMENT"}}"#,
            "400",
        ),
        (
            "null_q0_with_401",
            r#"{"answers":{"q0":null},"error":{"code":401}}"#,
            "401",
        ),
    ] {
        let app = Router::new().route("/api/v1/decisions", post(move || async move { body }));
        let (url, server) = serve(app).await;
        let ctx = datafusion::prelude::SessionContext::new();
        register(
            &ctx,
            Arc::new(OpenRouter::new(Some("k".into()), &url).unwrap()),
        )
        .unwrap();
        sql(&ctx, "SET decisions.on_error = 'null'")
            .await
            .unwrap()
            .collect()
            .await
            .unwrap();
        let err = sql(&ctx, "SELECT noul('x', 'Q?')")
            .await
            .unwrap()
            .collect()
            .await
            .unwrap_err()
            .to_string();
        assert!(
            err.contains(expected_status),
            "{label}: expected fatal HTTP {expected_status}, got: {err}"
        );
        server.abort();
    }

    // 2. Truncated 1 MiB error body cut right after `"status"` (before `:`) still fails closed.
    let trunc_before_colon = format!(
        r#"{{"error":{{"code":"moderation","pad":"{}","status":"PERMISSION_DENIED"}}}}"#,
        "a".repeat(1_048_529)
    );
    assert!(trunc_before_colon.len() > 1_048_576);
    assert!(
        trunc_before_colon.as_bytes()[..1_048_576].ends_with(b",\"status\""),
        "expected cut immediately after \"status\", got suffix: {:?}",
        &trunc_before_colon[1_048_555..1_048_576]
    );
    let body = Arc::new(trunc_before_colon);
    let body_c = body.clone();
    let app = Router::new().route(
        "/v1/systemone",
        post(move || {
            let b = body_c.as_ref().clone();
            async move { (StatusCode::FORBIDDEN, b) }
        }),
    );
    let (url, server) = serve(app).await;
    let ctx = datafusion::prelude::SessionContext::new();
    register(
        &ctx,
        Arc::new(TypeSafe::new(Some("k".into()), &url).unwrap()),
    )
    .unwrap();
    sql(&ctx, "SET decisions.on_error = 'null'")
        .await
        .unwrap()
        .collect()
        .await
        .unwrap();
    assert!(
        sql(&ctx, "SELECT noul('x', 'Q?')")
            .await
            .unwrap()
            .collect()
            .await
            .is_err(),
        "truncated body cut right after \"status\" before ':' must fail closed"
    );
    server.abort();
}
