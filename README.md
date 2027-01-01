# datafusion-decisions

Calibrated decision models inside [Apache DataFusion](https://datafusion.apache.org/) at warehouse scale. Instead of generating prose and regex-parsing text, decision models ([Google Gemini Decisions](https://ai.google.dev/gemini-api/docs/decisions), [TypeSafe Jev](https://typesafe.ai/), [OpenRouter Decisions](https://openrouter.ai/docs/api/reference/decisions), and compatible servers) return calibrated probabilities, discrete choices, and rubric scores with zero generated text tokens.

This crate does not vendor or fork DataFusion. You depend on DataFusion from crates.io and register four SQL functions on a `SessionContext`: `noul`, `choice`, `score`, and `decisions`.

## SQL surface (Google Decisions naming)

The SQL function names, parameter names, and return struct fields follow Google's Decisions API conventions while translating transparently across Google Direct, TypeSafe Direct, OpenRouter, and compatible endpoints:

- **`noul(input, instructions, criteria => ..., model => ...)`** → `Float64`
  Yes or no probability from `0.0` to `1.0`. Optional `criteria` accepts `{"true_description": "...", "false_description": "..."}` (Google style) or `{"true": "...", "false": "..."}` (TypeSafe/OpenRouter style) and translates automatically to the active server's wire format.
- **`choice(input, instructions, criteria, model => ...)`** → `Struct { choice: Utf8, confidence: Float64, probabilities: Map<Utf8, Float64> }`
  Pick one option from `criteria` (`{"option_id": "description", ...}`) and keep the calibrated distribution.
- **`score(input, instructions, criteria, model => ...)`** → `Struct { score: Float64, confidence: Float64, probabilities: Map<Utf8, Float64>, legend: Map<Utf8, Utf8> }`
  Rate `input` across ordered rubric levels (`["level 0", "level 1", ...]`). `score` is the probability-weighted expected level index.
- **`decisions(input, questions, model => ...)`** → `Utf8`
  Evaluate multiple questions about the same row in one request (up to 1,000 questions on Google Gemini Decisions) or use provider-specific primitives (such as `multi_choice` or `extract_*` on OpenRouter). Returns the server's raw response text unchanged (while failing closed on whole-request `prompt_feedback.block_reason` safety blocks).

Leave `model` off to use the server default (`gemini-decision-2` on Google, `jev-1.16.0` on TypeSafe, `typesafe/jev-1.16` on OpenRouter). Override per query with `SET decisions.model = '...'` or per call with `model => '...'`. `SET decisions.on_error = 'null'` turns recoverable per-row errors (including safety blocks and refusals) into SQL `NULL`; `fail` (the default) stops the query. Missing API keys and invalid literal arguments still fail while planning.

## Quick start

This crate was written and tested against DataFusion `56.1.0` and Arrow `60.3.0`.

```toml
[dependencies]
datafusion-decisions = { git = "https://github.com/parable-work/datafusion-decisions", tag = "v2.0.0" }
datafusion = "=56.1.0"
```

```rust
use std::sync::Arc;

use datafusion::prelude::SessionContext;
use datafusion_decisions::{register, sql, Google};

let ctx = SessionContext::new();
// Google Gemini Decisions direct. Reads GEMINI_API_KEY (or GOOGLE_API_KEY).
// Default model: gemini-decision-2. POST https://generativelanguage.googleapis.com/v1beta/decisions
register(&ctx, Arc::new(Google::from_env()?))?;

let batches = sql(
    &ctx,
    "SELECT noul(message, instructions => 'Is the customer asking for money back?') AS p_refund FROM tickets",
)
.await?
.collect()
.await?;
```

Run queries through `datafusion_decisions::sql`. That wrapper fills omitted optional arguments (`criteria` on `noul`, `model` on all four functions). `SessionContext::sql` requires every parameter to be passed explicitly.

Register one server per `SessionContext`. A second `register` fails because the function names are already taken.

### Supported providers

```rust
// Google Gemini Decisions direct. Reads GEMINI_API_KEY (or GOOGLE_API_KEY).
// Default model: gemini-decision-2
// POST https://generativelanguage.googleapis.com/v1beta/decisions
register(&ctx, Arc::new(datafusion_decisions::Google::from_env()?))?;

// TypeSafe Jev direct. Reads TYPESAFE_API_KEY.
// Default model: jev-1.16.0 (LTSafe)
// POST https://api.typesafe.ai/v1/systemone
register(&ctx, Arc::new(datafusion_decisions::TypeSafe::from_env()?))?;

// OpenRouter Decisions API. Reads OPENROUTER_API_KEY.
// Default model: typesafe/jev-1.16 (also supports google/gemini-decision-2, liquid/d1.3, cloudflare/clef-2, etc.)
// POST https://openrouter.ai/api/v1/decisions
register(&ctx, Arc::new(datafusion_decisions::OpenRouter::from_env()?))?;

// Any compatible System One or Google Decisions endpoint, with optional custom auth/headers/capabilities:
register(
    &ctx,
    Arc::new(
        datafusion_decisions::Compatible::new(
            Some(api_key),
            "https://example.test/v1/systemone",
            "your-model-id",
        )?
    ),
)?;
```

## Provider differences and diagnostics

Different decision models share almost identical semantics while differing in subtle wire details and limits. `datafusion-decisions` handles wire translation automatically and validates known provider/model limits before sending a request:

| Capability | Google Direct (`gemini-decision-2`) | TypeSafe Direct (`jev-1.16.0`) | OpenRouter (`/api/v1/decisions`) |
| --- | --- | --- | --- |
| Wire input key | `input` (structured JSON serialized to string; multimodal `Content` / `Content[]` requires explicit `.with_multimodal_input(true)`) | `state` (string, object, or array) | `state` (string, object, or array) |
| Auth header | `x-goog-api-key` | `Authorization: Bearer` | `Authorization: Bearer` |
| `noul` criteria wire keys | `true_description` / `false_description` | `true` / `false` | `true` / `false` |
| Questions per request | 1 to 1,000 (`[A-Za-z0-9_-]{1,64}`) | >= 1 | Model-dependent |
| Choice options | 2 to 255 | 1 to 255 | Model-dependent |
| Score levels | 2 to 255 non-empty strings | 2 to 10 (OpenAPI allows 1; lower via `with_capabilities` if needed) | Model-dependent (defaults to 2+; lower via `with_capabilities`) |
| JSON nesting limit | 100 levels (per field) | 64 levels (per field) | 64 levels (per field) |
| Question types in `decisions()` | `noul`, `choice`, `score` | `noul`, `choice`, `score` (`box` on `jev-1.14.0`+ via `with_header` + `with_body_field` or `with_capabilities`) | Open (`noul`, `predicate`, `choice`, `score`, `box` on `jev-1.14`+, `multi_choice`, `extract_*`, etc.) |
| Pricing metrics | $0.10 / 1M input tokens (`usage.total_input_tokens`) | Standard list rate $0.042 / 1M input tokens (1.1x on `api.us.typesafe.ai`) | `usage.cost` when reported |

Custom or future models can adjust limits and behavior with `DecisionProvider::with_capabilities`, `with_default_model`, `with_wire_format`, `with_auth`, `with_header`, `with_body_field`, `with_multimodal_input`, `with_max_request_bytes`, `with_max_response_bytes`, `with_retry_statuses`, `with_max_concurrency`, `with_batch_concurrency`, and `with_input_token_rate_nano_usd`. For example, to enable TypeSafe Direct `box` questions on `jev-1.14.0`+ with a shared reference image (note `with_body_field` sends the same `assets` map with every row, referenced by key in `input`/`instructions`/`criteria`):

```rust
let provider = TypeSafe::from_env()?
    .with_header("TypeSafe-Danger-Zone-Images", "true")?
    .with_body_field(
        "assets",
        serde_json::json!({"img0": {"format": "png", "data_base64": "..."}}),
    )?;
```

## Try it

```bash
GEMINI_API_KEY=... cargo run --example live
TYPESAFE_API_KEY=... cargo run --example live
OPENROUTER_API_KEY=... cargo run --example live
```

The rest of `cargo test` runs DataFusion against local mock HTTP servers so the planner, optimizer rules, spend guards, capability validator, and HTTP client are exercised without calling a hosted model:

```bash
cargo test
```

## Behavior worth knowing

- At most eight HTTP requests are in flight per process by default (configurable via `with_max_concurrency`). By default each DataFusion partition evaluates rows serially so stream cancellation or row failures never speculatively spend on later rows (parallelism scales across input partitions up to `max_concurrency`); call `with_batch_concurrency(n)` to also parallelize rows within a single partition with in-flight deduplication while keeping `LIMIT` queries without a blocking operator (sort, join, or aggregate) strictly serial. The 60-second per-request deadline starts after a concurrency permit is acquired. Unbilled connection failures and transient HTTP errors are retried with exponential backoff and `Retry-After` honoring (`408`/`429`/`500`/`502`/`503`/`504` on Google; `429`/`529` on TypeSafe; `408`/`429`/`502`/`503`/`504`/`524`/`529` on OpenRouter; `429`/`503`/`529` on `Compatible::new` and `408`/`429`/`502`/`503`/`504` on `Compatible::google`, all customizable via `with_retry_statuses`), up to four attempts.
- Identical canonical wire requests within one batch are sent once; the batch deduplication cache, concurrent request windows, and materialized batch outputs (`decisions`, `noul`, `choice`, and `score`) are tracked against DataFusion's `MemoryPool`.
- Cheap `WHERE` filters are pushed below paid decision evaluation, repeated identical expressions across `SELECT` and `WHERE` are computed once, and `LIMIT` (without an intervening sort, join, or aggregate) switches execution to demand-driven single-row chunks with serial partition polling so unconsumed rows are never paid for. Note that SQL `CASE` and `OR` evaluate async UDF inputs across all rows before branching; use a filtered subquery (`WHERE cheap_condition`) when you want to avoid paying for skipped rows. Similarly, because DataFusion evaluates async UDFs inside projection/filter operators, compute decision calls in a `SELECT` subquery or CTE first before referencing their alias in `ORDER BY`, `GROUP BY`, `FILTER`, window functions, outer join `ON`, correlated subqueries, `VALUES`, `UPDATE`, `DELETE`, or nested inside another decision call.
- `input` can be UTF-8 text, JSON text, Arrow `Struct`, `Map`, `List`, `arrow.json`, `datafusion-functions-json` Union, or Parquet `Variant` (unsupported top-level column types such as integers or raw binary are rejected at planning time). On Google Direct, plain text rows are never promoted into multimodal `Content` blocks unless `.with_multimodal_input(true)` is explicitly enabled.
- Provider safety blocks (`prompt_feedback.block_reason` or Google HTTP 400 safety errors), OpenRouter 403 moderation blocks, and context-length row errors (`max_tokens_exceeded`) fail closed under the default `fail` policy and become SQL `NULL` under `SET decisions.on_error = 'null'`. Typed wrappers (`noul`, `choice`, `score`) also fail closed on per-question refusals (`type: "refusal"`), while `decisions()` returns arbitrary HTTP 200 payloads unchanged (including per-question refusals or provider-specific 200 envelopes) unless the whole request was blocked by `prompt_feedback.block_reason`. Configuration, redirect (`3xx`), authentication, and schema errors (`401`, `402`, non-moderation `403`, `404`, `405`, `422`, `501`, and non-row `400`) remain fatal even under `on_error = 'null'`, and error diagnostics never echo raw provider messages or user input.
- Use `SET decisions.model = '...'` to override the session default model and `RESET decisions.model` (or `RESET decisions.on_error`) through `datafusion_decisions::sql` to restore the provider default.

## Releases

This project uses [semantic versioning](https://semver.org/). Releases are cut from `main` by [release-plz](https://release-plz.dev/) from [conventional commits](https://www.conventionalcommits.org/). The crate is not published to crates.io.

## License

Apache-2.0. See [LICENSE](LICENSE).

## For an agent

```text
Add datafusion-decisions to this Rust project. Do not vendor or fork DataFusion.

The crate is written and tested against DataFusion 56.1.0 and Arrow 60.3.0:

[dependencies]
datafusion-decisions = { git = "https://github.com/parable-work/datafusion-decisions", tag = "v2.0.0" }
datafusion = "=56.1.0"

Register one server on a SessionContext before any decision query:

use std::sync::Arc;
use datafusion::prelude::SessionContext;
use datafusion_decisions::{register, sql, Google, OpenRouter, TypeSafe};

let ctx = SessionContext::new();
// Google::from_env() reads GEMINI_API_KEY (or GOOGLE_API_KEY), default model: gemini-decision-2
// TypeSafe::from_env() reads TYPESAFE_API_KEY, default model: jev-1.16.0
// OpenRouter::from_env() reads OPENROUTER_API_KEY, default model: typesafe/jev-1.16
register(&ctx, Arc::new(Google::from_env()?))?;

Run SQL through datafusion_decisions::sql so omitted optional arguments are filled:

SELECT noul(message, instructions => 'Is the customer asking for money back?') AS p_refund FROM tickets;

SELECT choice(message, instructions => 'Which queue should handle this?', criteria => '{"billing":"Charges, invoices, refunds","technical":"Bugs and outages","other":"Anything else"}') AS queue FROM tickets;

SELECT score(message, instructions => 'How soon does this need a reply?', criteria => '["Can wait a week","This week","Today"]') AS urgency FROM tickets;

SELECT decisions(
  message,
  questions => '{
    "refund": {
      "type": "noul",
      "instructions": "Is the customer asking for money back?"
    },
    "queue": {
      "type": "choice",
      "instructions": "Which queue should handle this?",
      "criteria": {
        "billing": "Charges and refunds",
        "other": "Anything else"
      }
    }
  }'
) AS raw
FROM tickets;

noul returns Float64. choice returns Struct{choice, confidence, probabilities}. score returns Struct{score, confidence, probabilities, legend}. decisions returns the raw response text unchanged. Pass model => '...' to override per call, or SET decisions.model = '...'. SET decisions.on_error = 'null' turns recoverable row errors into NULL. Keep API keys in the environment. Do not commit them.
```
