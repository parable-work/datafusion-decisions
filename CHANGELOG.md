# Changelog

All notable changes to this project will be documented in this file.

## [2.0.0]

### Breaking Changes

- Renamed crate and repository from `jev-datafusion` to `datafusion-decisions`.
- Upgraded Apache DataFusion to `56.1.0`, Arrow/Parquet to `60.3.0`, and `datafusion-functions-json` to `0.56.0` (MSRV `1.95`).
- Aligned SQL function names, parameter names, and result structs with Google's Decisions API:
  - Renamed `ask(...)` to `decisions(...)`.
  - Renamed SQL parameter `state` to `input`.
  - Renamed `choice(...)` result struct field `label` to `choice` (`Struct{choice, confidence, probabilities}`).
  - Added `legend` (`Map<Utf8, Utf8>`) to `score(...)` result struct (`Struct{score, confidence, probabilities, legend}`).
  - Renamed session settings prefix from `jev.*` to `decisions.*` (`SET decisions.model`, `SET decisions.on_error`).
  - Renamed Rust public types (`JevProvider` → `DecisionProvider`, `JevUdf` → `DecisionUdf`, `JevConfig` → `DecisionsConfig`, `JevMetrics` → `DecisionMetrics`, `JevRequest` → `DecisionRequest`), marked public enums and `DecisionHttpError` `#[non_exhaustive]`, and replaced `normalize_jev_sql` with AST-direct normalization inside `datafusion_decisions::sql` (no lossy SQL text round-trip; honors session dialect and parser options).

### Added

- First-class `Google` provider for Google's Gemini Decisions API (`POST https://generativelanguage.googleapis.com/v1beta/decisions`, `x-goog-api-key`, default `gemini-decision-2`, explicit opt-in multimodal `Content`/`Content[]` passthrough via `with_multimodal_input(true)`, structured JSON string serialization, `prompt_feedback` safety handling, `usage.total_input_tokens` metering at $0.10/1M tokens).
- `ProviderCapabilities`, `WireFormat`, `AuthScheme`, `Compatible::from_env`, and builder methods (`with_default_model`, `with_wire_format`, `with_auth`, `with_capabilities`, `with_header`, `with_body_field`, `with_multimodal_input`, `with_max_request_bytes`, `with_max_response_bytes`, `with_retry_statuses`, `with_max_concurrency`, `with_batch_concurrency`, `with_input_token_rate_nano_usd`) so any current or future decision model can be configured cleanly.
- `RESET decisions.model` and `RESET decisions.on_error` support via `datafusion_decisions::sql`.
- Automatic wire translation for `noul` criteria (`true_description`/`false_description` ↔ `true`/`false`), structured `input`/`state`, and `predicate` aliases across Google Direct, TypeSafe Direct, OpenRouter, and Compatible endpoints.
- Pre-flight capability validation (including session-aware `SET decisions.model` analyzer checks) and strictly allowlisted zero-leak HTTP error diagnostics.
- Open question types (`DecisionQuestionType::Other`) with arbitrary extension field forwarding (`DecisionQuestion.extra`) in `decisions(...)` to support `box` (on OpenRouter `typesafe/jev-1.14`+), `multi_choice`, `extract_*`, and future primitives.

### Changed

- Updated TypeSafe default model from `jev-1.13.0` to `jev-1.16.0` (LTSafe) and added `TypeSafe::US_BASE_URL` 1.1x pricing support.
- Migrated OpenRouter from `/api/alpha/decisions` to `/api/v1/decisions` and updated default model from `typesafe/jev-1.13` to `typesafe/jev-1.16`.

### Removed

- Removed legacy v1 `docs/images/` screenshots that depicted the removed `ask` / `jev.*` SQL surface.
- Removed `normalize_jev_sql` in favor of AST-direct normalization inside `datafusion_decisions::sql`.

## [1.0.0]

Initial stable release of `jev-datafusion` with `noul`, `choice`, `score`, and `ask` for TypeSafe, OpenRouter, and compatible System One servers.
