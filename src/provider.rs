use std::{
    borrow::Cow,
    collections::{BTreeMap, HashMap},
    fmt,
    sync::{
        atomic::{AtomicBool, AtomicU16, Ordering},
        Arc,
    },
    time::{Duration, Instant, SystemTime},
};

use datafusion::common::{DataFusionError, Result};
use futures::StreamExt;
use reqwest::header::{HeaderName, HeaderValue};
use serde_json::{Map, Value};
use tokio::sync::Semaphore;

use crate::{
    contract::{
        DecisionQuestion, DecisionQuestionType, DecisionRequest, GOOGLE_DEFAULT_MODEL,
        OPENROUTER_DEFAULT_MODEL, TYPESAFE_DEFAULT_MODEL,
    },
    metrics::DecisionMetrics,
    session::validate_model,
    state::{
        canonical_bytes_with_limits, canonical_json_string, validate_value_depth,
        DEFAULT_MAX_NESTING, DEFAULT_MAX_REQUEST_BYTES, DEFAULT_MAX_RESPONSE_BYTES,
        ENVELOPE_NESTING_SLACK, HARD_MAX_NESTING,
    },
};

pub const PROCESS_MAX_CONCURRENCY: usize = 8;
const MAX_ATTEMPTS: usize = 4;
const REQUEST_TIMEOUT: Duration = Duration::from_secs(60);
const MAX_ERROR_BODY_BYTES: usize = 1_048_576;
const MAX_LABEL_CHARS: usize = 64;

static HTTP_PERMITS: Semaphore = Semaphore::const_new(PROCESS_MAX_CONCURRENCY);

const GOOGLE_KEY: &str = "GEMINI_API_KEY";
const GOOGLE_FALLBACK_KEY: &str = "GOOGLE_API_KEY";
const TYPESAFE_KEY: &str = "TYPESAFE_API_KEY";
const OPENROUTER_KEY: &str = "OPENROUTER_API_KEY";
const COMPATIBLE_KEY: &str = "DECISIONS_API_KEY";

const ROW_RECOVERABLE_CODES: &[&str] = &[
    "safety",
    "prohibited_content",
    "blocklist",
    "image_safety",
    "image_prohibited_content",
    "image_recitation",
    "image_other",
    "content_blocked",
    "content_policy_violation",
    "refusal",
    "recitation",
    "language",
    "spii",
    "max_tokens_exceeded",
    "context_length_exceeded",
    "string_too_long",
    "request_too_large",
    "moderation",
    "flagged",
];

const RESERVED_FRAMING_HEADERS: &[&str] = &[
    "content-type",
    "content-length",
    "host",
    "transfer-encoding",
    "connection",
    "te",
    "trailer",
    "upgrade",
];

const RESERVED_HEADERS: &[&str] = &[
    "authorization",
    "x-goog-api-key",
    "content-type",
    "content-length",
    "host",
    "transfer-encoding",
    "connection",
    "te",
    "trailer",
    "upgrade",
];

const RESERVED_BODY_FIELDS: &[&str] = &["model", "input", "state", "questions"];

/// Wire JSON dialect spoken by a decision server.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum WireFormat {
    /// Google Gemini Decisions API (`POST /v1beta/decisions`).
    /// Uses `input`, `true_description`/`false_description` for `noul` criteria,
    /// string descriptions for `choice`/`score`, and `usage.total_input_tokens`.
    Google,
    /// System One / OpenRouter Decisions API (`POST /v1/systemone`, `POST /api/v1/decisions`).
    /// Uses `state`, `true`/`false` for `noul` criteria, structured criteria,
    /// and `usage.input_tokens`.
    SystemOne,
}

/// Authentication scheme used when sending HTTP requests.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum AuthScheme {
    /// `Authorization: Bearer <key>`
    Bearer,
    /// Custom header name such as `x-goog-api-key`.
    Header(String),
    /// No API key header required (for local or unauthenticated proxies).
    None,
}

/// Per-provider and per-model payload limits validated before sending requests.
///
/// Direct providers ship with their documented limits so invalid queries fail
/// immediately with actionable messages. Custom or future models can override
/// these limits via [`DecisionProvider::with_capabilities`].
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct ProviderCapabilities {
    pub provider_name: String,
    pub min_questions: usize,
    pub max_questions: Option<usize>,
    pub min_choice_options: usize,
    pub max_choice_options: Option<usize>,
    pub min_score_levels: usize,
    pub max_score_levels: Option<usize>,
    pub max_nesting_depth: usize,
    pub allow_empty_input: bool,
    pub require_instructions: bool,
    pub strict_question_keys: bool,
    pub strict_choice_option_keys: bool,
    pub require_non_empty_score_levels: bool,
    /// Allowed question types, or `None` if the server accepts arbitrary/open types.
    pub supported_question_types: Option<Vec<String>>,
}

impl ProviderCapabilities {
    pub fn google() -> Self {
        Self {
            provider_name: "Google Gemini Decisions".into(),
            min_questions: 1,
            max_questions: Some(1_000),
            min_choice_options: 2,
            max_choice_options: Some(255),
            min_score_levels: 2,
            max_score_levels: Some(255),
            max_nesting_depth: 100,
            allow_empty_input: false,
            require_instructions: true,
            strict_question_keys: true,
            strict_choice_option_keys: true,
            require_non_empty_score_levels: true,
            supported_question_types: Some(vec!["noul".into(), "choice".into(), "score".into()]),
        }
    }

    pub fn typesafe() -> Self {
        Self {
            provider_name: "TypeSafe".into(),
            min_questions: 1,
            max_questions: None,
            min_choice_options: 1,
            max_choice_options: Some(255),
            // TypeSafe's OpenAPI allows minItems: 1, while the user guide recommends
            // at least two levels. Default to 2 to catch single-level rubric mistakes
            // early; callers can lower `min_score_levels` to 1 via `with_capabilities`.
            min_score_levels: 2,
            max_score_levels: Some(10),
            max_nesting_depth: DEFAULT_MAX_NESTING,
            allow_empty_input: true,
            require_instructions: false,
            strict_question_keys: false,
            strict_choice_option_keys: false,
            require_non_empty_score_levels: false,
            // TypeSafe Direct `box` requires `jev-1.14.0`+, the
            // `TypeSafe-Danger-Zone-Images: true` header, and top-level `assets`
            // (enabled automatically when both are configured via `with_header` and
            // `with_body_field`, or via `with_capabilities`).
            supported_question_types: Some(vec!["noul".into(), "choice".into(), "score".into()]),
        }
    }

    pub fn openrouter() -> Self {
        Self {
            provider_name: "OpenRouter".into(),
            min_questions: 1,
            max_questions: None,
            min_choice_options: 1,
            max_choice_options: None,
            min_score_levels: 2,
            max_score_levels: None,
            max_nesting_depth: DEFAULT_MAX_NESTING,
            allow_empty_input: true,
            require_instructions: false,
            strict_question_keys: false,
            strict_choice_option_keys: false,
            require_non_empty_score_levels: false,
            supported_question_types: None,
        }
    }

    pub fn compatible(provider_name: impl Into<String>) -> Self {
        Self {
            provider_name: provider_name.into(),
            ..Self::openrouter()
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ServerKind {
    Google,
    TypeSafe,
    OpenRouter,
    Compatible,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct ModelRate {
    model: &'static str,
    /// Picodollars (1e-12 USD) per input token so fractional nanodollar rates
    /// like 46.2 nUSD/token (US regional 1.1x) stay exact integer math.
    pico_per_token: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Pricing {
    /// Known standard list input-token rates for specific model ids.
    /// `fallback_to_requested` is true for providers whose response omits `model` (Google).
    ModelRates {
        rates: &'static [ModelRate],
        fallback_to_requested: bool,
    },
    /// Flat custom input-token rate in picodollars per token.
    FlatRate { pico_per_token: u64 },
    /// Prefer `usage.cost` in dollars when the server reports it.
    ReportedCost,
}

const GOOGLE_RATES: &[ModelRate] = &[
    ModelRate {
        model: "gemini-decision-2",
        pico_per_token: 100_000, // $0.10 / 1M input tokens
    },
    ModelRate {
        model: "gemini-decision-1",
        pico_per_token: 100_000, // $0.10 / 1M input tokens
    },
];

// Standard list rates ($0.042 / 1M input tokens; temporary promotional discounts are not modeled).
const TYPESAFE_RATES: &[ModelRate] = &[
    ModelRate {
        model: "jev-1.16.0",
        pico_per_token: 42_000,
    },
    ModelRate {
        model: "jev-1.14.0",
        pico_per_token: 42_000,
    },
    ModelRate {
        model: "jev-1.13.0",
        pico_per_token: 42_000,
    },
];

const TYPESAFE_US_RATES: &[ModelRate] = &[
    ModelRate {
        model: "jev-1.16.0",
        pico_per_token: 46_200, // 1.1x standard rate on api.us.typesafe.ai
    },
    ModelRate {
        model: "jev-1.14.0",
        pico_per_token: 46_200,
    },
    ModelRate {
        model: "jev-1.13.0",
        pico_per_token: 46_200,
    },
];

#[derive(Clone)]
pub struct DecisionProvider {
    pub(crate) api_key: Option<String>,
    pub(crate) endpoint: String,
    pub(crate) default_model: String,
    pub(crate) key_name: &'static str,
    kind: ServerKind,
    wire_format: WireFormat,
    auth: AuthScheme,
    capabilities: ProviderCapabilities,
    custom_capabilities: bool,
    multimodal_input: bool,
    max_request_bytes: usize,
    max_response_bytes: usize,
    retry_statuses: Vec<u16>,
    custom_retry_statuses: bool,
    custom_permits: Option<Arc<Semaphore>>,
    batch_concurrency: usize,
    pricing: Pricing,
    extra_headers: Vec<(HeaderName, HeaderValue)>,
    extra_body_fields: BTreeMap<String, Value>,
    pub(crate) client: reqwest::Client,
}

impl fmt::Debug for DecisionProvider {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("DecisionProvider")
            .field("server", &self.kind)
            .field("wire_format", &self.wire_format)
            .field("configured", &self.is_configured())
            .field("default_model", &self.default_model)
            .field("multimodal_input", &self.multimodal_input)
            .finish_non_exhaustive()
    }
}

#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct DecisionHttpError {
    pub provider: String,
    pub status: u16,
    pub function: String,
    pub fatal: bool,
    pub detail: Option<String>,
}

impl fmt::Display for DecisionHttpError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.detail {
            Some(detail) => write!(
                formatter,
                "{} HTTP {} for {}: {}",
                self.provider, self.status, self.function, detail
            ),
            None => write!(
                formatter,
                "{} HTTP {} for {}",
                self.provider, self.status, self.function
            ),
        }
    }
}
impl std::error::Error for DecisionHttpError {}

/// Google's Gemini Decisions API (`POST /v1beta/decisions`).
///
/// Reads `GEMINI_API_KEY` (falling back to `GOOGLE_API_KEY`).
/// Default model: `gemini-decision-2`.
pub struct Google;

impl Google {
    pub const DEFAULT_BASE_URL: &'static str = "https://generativelanguage.googleapis.com";
    pub const DEFAULT_MODEL: &'static str = GOOGLE_DEFAULT_MODEL;

    pub fn from_env() -> Result<DecisionProvider> {
        let key = env_key(GOOGLE_KEY).or_else(|| env_key(GOOGLE_FALLBACK_KEY));
        Self::new(key, Self::DEFAULT_BASE_URL)
    }

    #[allow(clippy::new_ret_no_self)]
    pub fn new(api_key: Option<String>, base_url: &str) -> Result<DecisionProvider> {
        let endpoint = join_url(base_url, "/v1beta/decisions")?;
        DecisionProvider::build(
            api_key,
            &endpoint,
            Self::DEFAULT_MODEL,
            GOOGLE_KEY,
            ServerKind::Google,
            WireFormat::Google,
            AuthScheme::Header("x-goog-api-key".into()),
            ProviderCapabilities::google(),
            vec![408, 429, 500, 502, 503, 504],
            Pricing::ModelRates {
                rates: GOOGLE_RATES,
                fallback_to_requested: true,
            },
        )
    }
}

/// TypeSafe's System One API (`POST /v1/systemone`).
///
/// Reads `TYPESAFE_API_KEY`. Default model: `jev-1.16.0` (LTSafe).
pub struct TypeSafe;

impl TypeSafe {
    pub const DEFAULT_BASE_URL: &'static str = "https://api.typesafe.ai";
    pub const US_BASE_URL: &'static str = "https://api.us.typesafe.ai";
    pub const DEFAULT_MODEL: &'static str = TYPESAFE_DEFAULT_MODEL;

    pub fn from_env() -> Result<DecisionProvider> {
        Self::new(env_key(TYPESAFE_KEY), Self::DEFAULT_BASE_URL)
    }

    #[allow(clippy::new_ret_no_self)]
    pub fn new(api_key: Option<String>, base_url: &str) -> Result<DecisionProvider> {
        let endpoint = join_url(base_url, "/v1/systemone")?;
        let rates = if is_us_typesafe_base_url(base_url) {
            TYPESAFE_US_RATES
        } else {
            TYPESAFE_RATES
        };
        DecisionProvider::build(
            api_key,
            &endpoint,
            Self::DEFAULT_MODEL,
            TYPESAFE_KEY,
            ServerKind::TypeSafe,
            WireFormat::SystemOne,
            AuthScheme::Bearer,
            ProviderCapabilities::typesafe(),
            vec![429, 529],
            Pricing::ModelRates {
                rates,
                fallback_to_requested: false,
            },
        )
    }
}

/// OpenRouter's Decisions API (`POST /api/v1/decisions`).
///
/// Reads `OPENROUTER_API_KEY`. Supports TypeSafe Jev (`typesafe/jev-1.16`),
/// Google Gemini Decisions (`google/gemini-decision-2`), Liquid, Cloudflare,
/// Perplexity, OpenAI, and any other decision model on OpenRouter.
pub struct OpenRouter;

impl OpenRouter {
    pub const DEFAULT_BASE_URL: &'static str = "https://openrouter.ai";
    pub const DEFAULT_MODEL: &'static str = OPENROUTER_DEFAULT_MODEL;
    pub const GEMINI_MODEL: &'static str = "google/gemini-decision-2";

    pub fn from_env() -> Result<DecisionProvider> {
        Self::new(env_key(OPENROUTER_KEY), Self::DEFAULT_BASE_URL)
    }

    #[allow(clippy::new_ret_no_self)]
    pub fn new(api_key: Option<String>, base_url: &str) -> Result<DecisionProvider> {
        let endpoint = join_url(base_url, "/api/v1/decisions")?;
        DecisionProvider::build(
            api_key,
            &endpoint,
            Self::DEFAULT_MODEL,
            OPENROUTER_KEY,
            ServerKind::OpenRouter,
            WireFormat::SystemOne,
            AuthScheme::Bearer,
            ProviderCapabilities::openrouter(),
            vec![408, 429, 502, 503, 504, 524, 529],
            Pricing::ReportedCost,
        )
    }
}

/// Any HTTP endpoint that speaks either the System One or Google Decisions wire format.
///
/// Use this for gateways (such as Vercel AI Gateway), proxies, self-hosted
/// decision servers, or future decision model providers.
pub struct Compatible;

impl Compatible {
    /// System One wire format reading `DECISIONS_API_KEY` from the environment.
    pub fn from_env(endpoint: &str, default_model: impl Into<String>) -> Result<DecisionProvider> {
        Self::new(env_key(COMPATIBLE_KEY), endpoint, default_model)
    }

    /// System One wire format (`state`, `Authorization: Bearer <key>`).
    #[allow(clippy::new_ret_no_self)]
    pub fn new(
        api_key: Option<String>,
        endpoint: &str,
        default_model: impl Into<String>,
    ) -> Result<DecisionProvider> {
        let model = default_model.into();
        validate_model(Some(&model))?;
        DecisionProvider::build(
            api_key,
            endpoint,
            &model,
            COMPATIBLE_KEY,
            ServerKind::Compatible,
            WireFormat::SystemOne,
            AuthScheme::Bearer,
            ProviderCapabilities::compatible("Compatible"),
            vec![429, 503, 529],
            Pricing::ReportedCost,
        )
    }

    /// Google Decisions wire format (`input`, `x-goog-api-key: <key>`).
    pub fn google(
        api_key: Option<String>,
        endpoint: &str,
        default_model: impl Into<String>,
    ) -> Result<DecisionProvider> {
        let model = default_model.into();
        validate_model(Some(&model))?;
        DecisionProvider::build(
            api_key,
            endpoint,
            &model,
            COMPATIBLE_KEY,
            ServerKind::Compatible,
            WireFormat::Google,
            AuthScheme::Header("x-goog-api-key".into()),
            ProviderCapabilities::compatible("Compatible"),
            vec![408, 429, 502, 503, 504],
            Pricing::ReportedCost,
        )
    }
}

fn env_key(name: &str) -> Option<String> {
    std::env::var(name)
        .ok()
        .filter(|value| !value.trim().is_empty())
}

fn join_url(base_url: &str, path: &str) -> Result<String> {
    let trimmed = base_url.trim();
    let url = reqwest::Url::parse(trimmed)
        .map_err(|_| DataFusionError::Plan("invalid decisions base URL".into()))?;
    if !matches!(url.scheme(), "http" | "https") || url.host_str().is_none() {
        return datafusion::common::plan_err!(
            "decisions base URL must use http or https with a valid host"
        );
    }
    if !url.username().is_empty() || url.password().is_some() {
        return datafusion::common::plan_err!(
            "decisions base URL must not include embedded credentials; use AuthScheme instead"
        );
    }
    if url.query().is_some() || url.fragment().is_some() {
        return datafusion::common::plan_err!(
            "decisions base URL must not include a query string or fragment; pass a full endpoint to Compatible::new if query parameters are required"
        );
    }
    Ok(format!("{}{path}", trimmed.trim_end_matches('/')))
}

fn is_us_typesafe_base_url(base_url: &str) -> bool {
    reqwest::Url::parse(base_url)
        .ok()
        .and_then(|url| {
            url.host_str()
                .map(|host| host.eq_ignore_ascii_case("api.us.typesafe.ai"))
        })
        .unwrap_or(false)
}

fn validate_endpoint(endpoint: &str) -> Result<String> {
    let trimmed = endpoint.trim();
    let url = reqwest::Url::parse(trimmed)
        .map_err(|_| DataFusionError::Plan("invalid decisions endpoint URL".into()))?;
    if !matches!(url.scheme(), "http" | "https") || url.host_str().is_none() {
        return datafusion::common::plan_err!(
            "decisions endpoint URL must use http or https with a valid host"
        );
    }
    if !url.username().is_empty() || url.password().is_some() {
        return datafusion::common::plan_err!(
            "decisions endpoint URL must not include embedded credentials; use AuthScheme instead"
        );
    }
    if url.fragment().is_some() {
        return datafusion::common::plan_err!("decisions endpoint URL must not include a fragment");
    }
    Ok(trimmed.to_owned())
}

fn validate_api_key(api_key: Option<String>, key_name: &str) -> Result<Option<String>> {
    let Some(raw) = api_key else {
        return Ok(None);
    };
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Ok(None);
    }
    if trimmed.chars().any(char::is_control) || HeaderValue::from_str(trimmed).is_err() {
        return datafusion::common::plan_err!("{key_name} contains invalid HTTP header characters");
    }
    Ok(Some(trimmed.to_owned()))
}

fn validate_auth_scheme(auth: &AuthScheme) -> Result<()> {
    if let AuthScheme::Header(name) = auth {
        let parsed = HeaderName::from_bytes(name.as_bytes()).map_err(|_| {
            DataFusionError::Plan(format!(
                "invalid auth header name '{}'",
                bounded_label(name)
            ))
        })?;
        if RESERVED_FRAMING_HEADERS.contains(&parsed.as_str()) {
            return datafusion::common::plan_err!(
                "auth header '{parsed}' is a reserved HTTP framing header"
            );
        }
    }
    Ok(())
}

impl DecisionProvider {
    #[allow(clippy::too_many_arguments)]
    fn build(
        api_key: Option<String>,
        endpoint: &str,
        default_model: &str,
        key_name: &'static str,
        kind: ServerKind,
        wire_format: WireFormat,
        auth: AuthScheme,
        capabilities: ProviderCapabilities,
        retry_statuses: Vec<u16>,
        pricing: Pricing,
    ) -> Result<Self> {
        let endpoint = validate_endpoint(endpoint)?;
        let api_key = validate_api_key(api_key, key_name)?;
        validate_auth_scheme(&auth)?;
        let client = reqwest::Client::builder()
            .redirect(reqwest::redirect::Policy::none())
            .connect_timeout(Duration::from_secs(5))
            .timeout(REQUEST_TIMEOUT)
            .build()
            .map_err(|_| {
                DataFusionError::Execution("could not initialize decisions HTTP client".into())
            })?;
        Ok(Self {
            api_key,
            endpoint,
            default_model: default_model.to_owned(),
            key_name,
            kind,
            wire_format,
            auth,
            capabilities,
            custom_capabilities: false,
            multimodal_input: false,
            max_request_bytes: DEFAULT_MAX_REQUEST_BYTES,
            max_response_bytes: DEFAULT_MAX_RESPONSE_BYTES,
            retry_statuses,
            custom_retry_statuses: false,
            custom_permits: None,
            batch_concurrency: 1,
            pricing,
            extra_headers: Vec::new(),
            extra_body_fields: BTreeMap::new(),
            client,
        })
    }

    pub fn with_default_model(mut self, model: impl Into<String>) -> Result<Self> {
        let model = model.into();
        validate_model(Some(&model))?;
        self.default_model = model;
        Ok(self)
    }

    pub fn with_wire_format(mut self, wire_format: WireFormat) -> Self {
        self.wire_format = wire_format;
        self
    }

    pub fn with_auth(mut self, auth: AuthScheme) -> Result<Self> {
        validate_auth_scheme(&auth)?;
        if let AuthScheme::Header(auth_header) = &auth {
            if self
                .extra_headers
                .iter()
                .any(|(existing, _)| existing.as_str().eq_ignore_ascii_case(auth_header))
            {
                return datafusion::common::plan_err!(
                    "auth header '{}' conflicts with an existing custom header set via with_header",
                    bounded_label(auth_header)
                );
            }
        }
        self.auth = auth;
        Ok(self)
    }

    pub fn with_capabilities(mut self, capabilities: ProviderCapabilities) -> Self {
        self.capabilities = capabilities;
        self.custom_capabilities = true;
        self
    }

    /// Opt in to passing structured Google Decisions multimodal `Content` / `Content[]`
    /// blocks through to `WireFormat::Google` endpoints.
    ///
    /// Disabled by default so untrusted user text containing JSON like
    /// `{"type":"video","uri":"..."}` is never promoted into a remote media fetch.
    pub fn with_multimodal_input(mut self, enabled: bool) -> Self {
        self.multimodal_input = enabled;
        self
    }

    /// Configure the local maximum serialized JSON request size in bytes (default 1 MiB).
    pub fn with_max_request_bytes(mut self, bytes: usize) -> Result<Self> {
        if bytes == 0 {
            return datafusion::common::plan_err!("max_request_bytes must be greater than zero");
        }
        self.max_request_bytes = bytes;
        let max_nesting = self
            .capabilities
            .max_nesting_depth
            .clamp(1, HARD_MAX_NESTING);
        self.validate_extra_body_fields(max_nesting)?;
        Ok(self)
    }

    /// Configure the local maximum response size in bytes (default 4 MiB).
    pub fn with_max_response_bytes(mut self, bytes: usize) -> Result<Self> {
        if bytes == 0 {
            return datafusion::common::plan_err!("max_response_bytes must be greater than zero");
        }
        self.max_response_bytes = bytes;
        Ok(self)
    }

    /// Override the HTTP status codes retried with exponential backoff.
    /// Only HTTP error statuses (`400..=599`) are permitted so successful `2xx`
    /// answers can never be re-billed.
    pub fn with_retry_statuses(mut self, statuses: Vec<u16>) -> Result<Self> {
        if let Some(bad) = statuses.iter().copied().find(|s| !(400..=599).contains(s)) {
            return datafusion::common::plan_err!(
                "retry status {bad} is invalid; only HTTP error statuses 400..=599 may be retried"
            );
        }
        self.retry_statuses = statuses;
        self.custom_retry_statuses = true;
        Ok(self)
    }

    /// Override the default process-global HTTP concurrency limit (8 in-flight
    /// requests across partitions/queries) with a provider-specific limit.
    ///
    /// By default each DataFusion partition evaluates rows serially so dropping
    /// a stream or hitting a row failure never speculatively spends on later
    /// rows; pair with [`Self::with_batch_concurrency`] to also parallelize rows
    /// within a single partition.
    pub fn with_max_concurrency(mut self, max_in_flight: usize) -> Result<Self> {
        if max_in_flight == 0 || max_in_flight > Semaphore::MAX_PERMITS {
            return datafusion::common::plan_err!(
                "max_concurrency must be between 1 and {}",
                Semaphore::MAX_PERMITS
            );
        }
        self.custom_permits = Some(Arc::new(Semaphore::new(max_in_flight)));
        Ok(self)
    }

    /// Configure how many rows within a single DataFusion partition may be
    /// evaluated concurrently for non-`LIMIT` queries (default `1`, strictly
    /// serial per partition for minimal speculative spend on cancellation/error).
    ///
    /// Raising this (for example alongside [`Self::with_max_concurrency`])
    /// parallelizes single-partition tables with in-flight deduplication while
    /// keeping `LIMIT` queries without a blocking operator (sort, join, or
    /// aggregate) strictly serial.
    pub fn with_batch_concurrency(mut self, rows_in_flight: usize) -> Result<Self> {
        if rows_in_flight == 0 || rows_in_flight > 256 {
            return datafusion::common::plan_err!("batch_concurrency must be between 1 and 256");
        }
        self.batch_concurrency = rows_in_flight;
        Ok(self)
    }

    pub(crate) fn batch_concurrency(&self) -> usize {
        self.batch_concurrency
    }

    /// Attach or replace a top-level request body field on every request (for
    /// example OpenRouter `provider` routing, `reference_date`, `session_id`, or
    /// TypeSafe `assets`). Reserved core keys (`model`, `input`, `state`,
    /// `questions`) are rejected case-insensitively.
    pub fn with_body_field(mut self, name: impl Into<String>, value: Value) -> Result<Self> {
        let name = name.into();
        if name.is_empty() || name != name.trim() {
            return datafusion::common::plan_err!(
                "request body field name cannot be empty or have surrounding whitespace"
            );
        }
        if RESERVED_BODY_FIELDS
            .iter()
            .any(|reserved| reserved.eq_ignore_ascii_case(&name))
        {
            return datafusion::common::plan_err!(
                "request body field '{}' is managed by DecisionProvider and cannot be overridden",
                bounded_label(&name)
            );
        }
        let max_nesting = self
            .capabilities
            .max_nesting_depth
            .clamp(1, HARD_MAX_NESTING);
        validate_value_depth(&value, max_nesting, "body field")
            .map_err(|err| DataFusionError::Plan(err.to_string()))?;
        canonical_bytes_with_limits(&value, max_nesting, self.max_request_bytes)
            .map_err(|err| DataFusionError::Plan(err.to_string()))?;
        let previous = self.extra_body_fields.insert(name.clone(), value);
        if let Err(err) = self.validate_extra_body_fields(max_nesting) {
            if let Some(prev) = previous {
                self.extra_body_fields.insert(name, prev);
            } else {
                self.extra_body_fields.remove(&name);
            }
            return Err(err);
        }
        Ok(self)
    }

    fn validate_extra_body_fields(&self, max_nesting: usize) -> Result<()> {
        if self.extra_body_fields.is_empty() {
            return Ok(());
        }
        let mut aggregate = Map::with_capacity(self.extra_body_fields.len());
        for (field_name, field_val) in &self.extra_body_fields {
            validate_value_depth(field_val, max_nesting, "body field")
                .map_err(|err| DataFusionError::Plan(err.to_string()))?;
            canonical_bytes_with_limits(field_val, max_nesting, self.max_request_bytes)
                .map_err(|err| DataFusionError::Plan(err.to_string()))?;
            aggregate.insert(field_name.clone(), field_val.clone());
        }
        // Validate the combined extra-fields object (including field names) so
        // multiple individually valid fields cannot together exceed max_request_bytes.
        canonical_bytes_with_limits(
            &Value::Object(aggregate),
            max_nesting.saturating_add(1),
            self.max_request_bytes,
        )
        .map_err(|err| DataFusionError::Plan(err.to_string()))?;
        Ok(())
    }

    /// Configure a flat input-token cost estimate in nanodollars per input token
    /// (for example `100` for $0.10 / 1M tokens, or `42` for $0.042 / 1M tokens).
    pub fn with_input_token_rate_nano_usd(mut self, nano_per_token: u64) -> Result<Self> {
        let pico_per_token = nano_per_token.checked_mul(1_000).ok_or_else(|| {
            DataFusionError::Plan("input token rate overflowed picodollar precision".into())
        })?;
        self.pricing = Pricing::FlatRate { pico_per_token };
        Ok(self)
    }

    /// Attach or replace a custom HTTP header on every request (for example
    /// `TypeSafe-Danger-Zone-Long-Context: true` or OpenRouter attribution headers).
    ///
    /// Reserved authentication and framing headers (`Authorization`, `x-goog-api-key`,
    /// `Content-Type`, `Content-Length`, `Host`) are rejected.
    pub fn with_header(mut self, name: impl AsRef<str>, value: impl AsRef<str>) -> Result<Self> {
        let name = HeaderName::from_bytes(name.as_ref().as_bytes()).map_err(|_| {
            DataFusionError::Plan(format!(
                "invalid HTTP header name '{}'",
                bounded_label(name.as_ref())
            ))
        })?;
        if RESERVED_HEADERS.contains(&name.as_str()) {
            return datafusion::common::plan_err!(
                "header '{name}' is managed by DecisionProvider and cannot be overridden via with_header"
            );
        }
        if let AuthScheme::Header(auth_header) = &self.auth {
            if name.as_str().eq_ignore_ascii_case(auth_header) {
                return datafusion::common::plan_err!(
                    "header '{name}' is managed by AuthScheme and cannot be overridden via with_header"
                );
            }
        }
        let value = HeaderValue::from_str(value.as_ref()).map_err(|_| {
            DataFusionError::Plan(format!("invalid HTTP header value for '{name}'"))
        })?;
        if let Some((_, existing)) = self
            .extra_headers
            .iter_mut()
            .find(|(existing_name, _)| *existing_name == name)
        {
            *existing = value;
        } else {
            self.extra_headers.push((name, value));
        }
        Ok(self)
    }

    pub fn wire_format(&self) -> WireFormat {
        self.wire_format
    }

    pub fn default_model(&self) -> &str {
        &self.default_model
    }

    pub fn capabilities(&self) -> &ProviderCapabilities {
        &self.capabilities
    }

    pub fn max_request_bytes(&self) -> usize {
        self.max_request_bytes
    }

    pub fn max_response_bytes(&self) -> usize {
        self.max_response_bytes
    }

    pub(crate) fn preserve_plain_utf8_input(&self) -> bool {
        self.wire_format == WireFormat::Google && !self.multimodal_input
    }

    pub(crate) fn is_configured(&self) -> bool {
        matches!(self.auth, AuthScheme::None) || self.api_key.is_some()
    }

    pub(crate) fn missing_key_message(&self, function: &str) -> String {
        match self.kind {
            ServerKind::Compatible => format!(
                "{function} requires {} (pass an api_key to Compatible::new, call Compatible::from_env, or configure AuthScheme::None)",
                self.key_name
            ),
            ServerKind::Google => format!(
                "{function} requires {} (or {GOOGLE_FALLBACK_KEY}) before planning a decision query",
                self.key_name
            ),
            _ => format!(
                "{function} requires {} before planning a decision query",
                self.key_name
            ),
        }
    }

    pub(crate) fn provider_name(&self) -> &str {
        &self.capabilities.provider_name
    }

    fn has_typesafe_image_box_config(&self) -> bool {
        let has_header = self.extra_headers.iter().any(|(name, value)| {
            name.as_str()
                .eq_ignore_ascii_case("typesafe-danger-zone-images")
                && value
                    .to_str()
                    .is_ok_and(|v| v.trim().eq_ignore_ascii_case("true"))
        });
        has_header && self.extra_body_fields.contains_key("assets")
    }

    /// Effective capability limits for a given target model.
    ///
    /// Explicit capabilities set via [`Self::with_capabilities`] always win.
    /// On OpenRouter, exact known model slugs inherit their documented limits so
    /// mismatches fail locally with clear diagnostics before spending a request,
    /// while unknown or future model slugs remain open.
    pub(crate) fn capabilities_for_model<'a>(
        &'a self,
        model: &str,
    ) -> Cow<'a, ProviderCapabilities> {
        if self.custom_capabilities {
            return Cow::Borrowed(&self.capabilities);
        }
        if self.kind == ServerKind::TypeSafe {
            if model != "jev-1.13.0" && self.has_typesafe_image_box_config() {
                let mut caps = self.capabilities.clone();
                if let Some(types) = &mut caps.supported_question_types {
                    if !types.iter().any(|t| t == "box") {
                        types.push("box".into());
                    }
                }
                return Cow::Owned(caps);
            }
            return Cow::Borrowed(&self.capabilities);
        }
        if self.kind != ServerKind::OpenRouter {
            return Cow::Borrowed(&self.capabilities);
        }
        match model {
            "google/gemini-decision-1" | "google/gemini-decision-2" => {
                let mut caps = ProviderCapabilities::google();
                caps.provider_name = format!("OpenRouter ({model})");
                caps.max_nesting_depth = DEFAULT_MAX_NESTING;
                Cow::Owned(caps)
            }
            "typesafe/jev-1.13" => {
                let mut caps = ProviderCapabilities::typesafe();
                caps.provider_name = format!("OpenRouter ({model})");
                Cow::Owned(caps)
            }
            "typesafe/jev-1.14" | "typesafe/jev-1.16" => {
                let mut caps = ProviderCapabilities::typesafe();
                caps.provider_name = format!("OpenRouter ({model})");
                if let Some(types) = &mut caps.supported_question_types {
                    if !types.iter().any(|t| t == "box") {
                        types.push("box".into());
                    }
                }
                Cow::Owned(caps)
            }
            _ => Cow::Borrowed(&self.capabilities),
        }
    }

    pub(crate) fn max_nesting_for_model(&self, model: &str) -> usize {
        self.capabilities_for_model(model).max_nesting_depth
    }

    pub(crate) fn validate_input_value(&self, input: &Value, model: &str) -> Result<()> {
        let caps = self.capabilities_for_model(model);
        validate_value_depth(input, caps.max_nesting_depth, "input")?;
        if self.wire_format == WireFormat::Google && self.multimodal_input {
            validate_google_multimodal_input(input, &caps.provider_name)?;
        }
        if !caps.allow_empty_input {
            match input {
                Value::String(text) if text.is_empty() => {
                    return datafusion::common::exec_err!(
                        "{} does not allow empty input",
                        caps.provider_name
                    );
                }
                Value::Array(items) if items.is_empty() => {
                    return datafusion::common::exec_err!(
                        "{} does not allow an empty input array",
                        caps.provider_name
                    );
                }
                _ => {}
            }
        }
        Ok(())
    }

    pub(crate) fn validate_criteria_for_model(
        &self,
        question_type: &DecisionQuestionType,
        criteria: Option<&Value>,
        model: &str,
        question_key: Option<&str>,
    ) -> Result<()> {
        let caps = self.capabilities_for_model(model);
        if let Some(criteria) = criteria {
            validate_value_depth(criteria, caps.max_nesting_depth, "criteria")?;
        }
        let label = question_key
            .map(|key| format!("question '{}' ({question_type})", bounded_label(key)))
            .unwrap_or_else(|| question_type.to_string());
        if question_type.is_noul_like() {
            return validate_noul_criteria(criteria, &label);
        }
        match question_type {
            DecisionQuestionType::Choice => {
                let Some(Value::Object(options)) = criteria else {
                    return datafusion::common::exec_err!(
                        "{label} criteria must be a JSON object mapping option keys to descriptions"
                    );
                };
                let count = options.len();
                if count < caps.min_choice_options {
                    return datafusion::common::exec_err!(
                        "{label} criteria has {count} option(s), but {} requires at least {} options{}",
                        caps.provider_name,
                        caps.min_choice_options,
                        caps.max_choice_options
                            .map(|max| format!(" (and at most {max})"))
                            .unwrap_or_default()
                    );
                }
                if let Some(max) = caps.max_choice_options {
                    if count > max {
                        return datafusion::common::exec_err!(
                            "{label} criteria has {count} options, but {} supports at most {max} choice options",
                            caps.provider_name
                        );
                    }
                }
                if caps.strict_choice_option_keys {
                    for key in options.keys() {
                        validate_google_option_key(key, &caps.provider_name)?;
                    }
                }
                Ok(())
            }
            DecisionQuestionType::Score => {
                let Some(Value::Array(levels)) = criteria else {
                    return datafusion::common::exec_err!(
                        "{label} criteria must be a JSON array of ordered level descriptions"
                    );
                };
                let count = levels.len();
                if count < caps.min_score_levels {
                    return datafusion::common::exec_err!(
                        "{label} criteria has {count} level(s), but {} requires at least {} ordered levels{}",
                        caps.provider_name,
                        caps.min_score_levels,
                        caps.max_score_levels
                            .map(|max| format!(" (and at most {max})"))
                            .unwrap_or_default()
                    );
                }
                if let Some(max) = caps.max_score_levels {
                    if count > max {
                        return datafusion::common::exec_err!(
                            "{label} criteria has {count} levels, but {} supports at most {max} score levels",
                            caps.provider_name
                        );
                    }
                }
                for (index, level) in levels.iter().enumerate() {
                    if level.is_null() {
                        return datafusion::common::exec_err!(
                            "{label} criteria level {index} cannot be null"
                        );
                    }
                    if caps.require_non_empty_score_levels
                        && matches!(level, Value::String(text) if text.trim().is_empty())
                    {
                        return datafusion::common::exec_err!(
                            "{label} criteria level {index} is empty, but {} requires non-empty score level descriptions",
                            caps.provider_name
                        );
                    }
                }
                Ok(())
            }
            DecisionQuestionType::Other(_) => Ok(()),
            DecisionQuestionType::Noul => unreachable!("handled by is_noul_like"),
        }
    }

    pub(crate) fn validate_questions_for_model(
        &self,
        questions: &HashMap<String, DecisionQuestion>,
        model: &str,
    ) -> Result<()> {
        let caps = self.capabilities_for_model(model);
        let count = questions.len();
        if count < caps.min_questions {
            return datafusion::common::exec_err!(
                "decisions questions cannot be empty ({} requires at least {} question)",
                caps.provider_name,
                caps.min_questions
            );
        }
        if let Some(max) = caps.max_questions {
            if count > max {
                return datafusion::common::exec_err!(
                    "decisions questions has {count} entries, but {} supports at most {max} questions per request",
                    caps.provider_name
                );
            }
        }
        let mut keys: Vec<&String> = questions.keys().collect();
        keys.sort();
        for key in keys {
            let question = &questions[key];
            if caps.strict_question_keys {
                validate_google_question_key(key, &caps.provider_name)?;
            } else if key.is_empty() {
                return datafusion::common::exec_err!("decision question key cannot be empty");
            }
            validate_question_extra_fields(key, question)?;
            for extra_val in question.extra.values() {
                validate_value_depth(extra_val, caps.max_nesting_depth, "questions field")?;
            }
            if let Some(instructions) = &question.instructions {
                validate_value_depth(
                    instructions,
                    caps.max_nesting_depth,
                    "questions instructions",
                )?;
                if self.wire_format == WireFormat::Google {
                    validate_google_instructions(key, instructions, &caps.provider_name)?;
                }
            }
            if let Some(supported) = &caps.supported_question_types {
                let effective_type = if question.r#type.is_noul_like() {
                    "noul"
                } else {
                    question.r#type.as_str()
                };
                if !supported.iter().any(|entry| entry == effective_type) {
                    let hint = if effective_type == "box" && self.kind == ServerKind::TypeSafe {
                        " (`box` on TypeSafe Direct requires jev-1.14.0+, with_header(\"TypeSafe-Danger-Zone-Images\", \"true\"), and with_body_field(\"assets\", ...), or overriding via with_capabilities)"
                    } else {
                        ""
                    };
                    return datafusion::common::exec_err!(
                        "question '{}' uses type '{}', which is not supported by {}{hint} (supported types: {})",
                        bounded_label(key),
                        bounded_label(question.r#type.as_str()),
                        caps.provider_name,
                        supported.join(", ")
                    );
                }
            }
            if caps.require_instructions {
                match &question.instructions {
                    None | Some(Value::Null) => {
                        return datafusion::common::exec_err!(
                            "question '{}' is missing instructions, which {} requires",
                            bounded_label(key),
                            caps.provider_name
                        );
                    }
                    Some(Value::String(text)) if text.is_empty() => {
                        return datafusion::common::exec_err!(
                            "question '{}' has empty instructions, which {} does not allow",
                            bounded_label(key),
                            caps.provider_name
                        );
                    }
                    _ => {}
                }
            }
            self.validate_criteria_for_model(
                &question.r#type,
                question.criteria.as_ref(),
                model,
                Some(key),
            )?;
        }
        Ok(())
    }

    /// Validate `request` against effective provider/model capabilities and
    /// encode it to deterministic canonical JSON wire bytes.
    pub fn encode_wire_request(&self, request: &DecisionRequest) -> Result<Vec<u8>> {
        validate_model(Some(&request.model))?;
        self.validate_input_value(&request.input, &request.model)?;
        self.validate_questions_for_model(&request.questions, &request.model)?;
        let max_nesting = self
            .max_nesting_for_model(&request.model)
            .clamp(1, HARD_MAX_NESTING);
        let mut wire = match self.wire_format {
            WireFormat::Google => encode_google_request(
                request,
                max_nesting,
                self.max_request_bytes,
                self.multimodal_input,
            )?,
            WireFormat::SystemOne => {
                encode_system_one_request(request, self.kind == ServerKind::TypeSafe)?
            }
        };
        if !self.extra_body_fields.is_empty() {
            // Extra-field sizes and number finiteness were already validated at
            // builder time (`with_body_field` / `with_max_request_bytes`); check
            // only per-model nesting depth by reference here to avoid redundant
            // cloning and double-serialization during validation.
            for field_val in self.extra_body_fields.values() {
                validate_value_depth(field_val, max_nesting, "body field")
                    .map_err(|err| DataFusionError::Plan(err.to_string()))?;
            }
            if let Some(obj) = wire.as_object_mut() {
                for (field_name, field_val) in &self.extra_body_fields {
                    obj.insert(field_name.clone(), field_val.clone());
                }
            }
        }
        // Field depths were already validated individually against `max_nesting`;
        // allow the outer request envelope (`model`, `state`/`input`, `questions`, question object)
        // on top of the per-field limit.
        canonical_bytes_with_limits(
            &wire,
            max_nesting.saturating_add(ENVELOPE_NESTING_SLACK),
            self.max_request_bytes,
        )
    }

    fn retries(&self, status: u16) -> bool {
        self.retry_statuses.contains(&status)
    }

    fn fatal_status(&self, status: u16, error_code: Option<&str>, force_fatal: bool) -> bool {
        match status {
            408 | 413 | 429 | 500 | 502 | 503 | 504 | 520..=524 | 529 => false,
            402 => force_fatal || error_code != Some("openrouter_in_flight_budget"),
            400 | 403 => {
                force_fatal
                    || !matches!(error_code, Some(code) if ROW_RECOVERABLE_CODES.contains(&code))
            }
            _ => true,
        }
    }

    pub(crate) fn classify_embedded_error(
        &self,
        numeric_codes: &[u16],
        body: &[u8],
        function: &str,
    ) -> DataFusionError {
        let (_, probe_code, probe_force_fatal) =
            parse_allowlisted_error_with_truncation(500, Some(body), false, self.key_name);
        let inferred_from_signal = match probe_code.as_deref() {
            Some("authentication" | "UNAUTHENTICATED" | "API_KEY_INVALID") => Some(401),
            Some("payment_required" | "openrouter_credits" | "openrouter_in_flight_budget") => {
                Some(402)
            }
            Some(
                "permission_denied"
                | "PERMISSION_DENIED"
                | "FREE_TIER_VERIFICATION_REQUIRED"
                | "openrouter_guardrail_budget"
                | "openrouter_key_limit"
                | "openrouter_workspace_budget",
            ) => Some(403),
            Some("not_found" | "NOT_FOUND" | "unknown_model" | "model_not_found") => Some(404),
            Some(
                "rate_limit_exceeded"
                | "too_many_requests"
                | "RESOURCE_EXHAUSTED"
                | "quota_exceeded"
                | "openrouter_guardrail_rate_limit"
                | "openrouter_new_account",
            ) => Some(429),
            Some("service_unavailable" | "UNAVAILABLE") => Some(503),
            Some("deadline_exceeded" | "DEADLINE_EXCEEDED") => Some(504),
            Some("unimplemented") => Some(501),
            Some("api_error" | "INTERNAL") => Some(500),
            Some("INVALID_ARGUMENT") => Some(400),
            Some(code) if ROW_RECOVERABLE_CODES.contains(&code) => Some(400),
            _ if probe_force_fatal => Some(400),
            _ => None,
        };

        let mut candidates: Vec<u16> = numeric_codes.to_vec();
        if let Some(inferred) = inferred_from_signal {
            if !candidates.contains(&inferred) {
                candidates.push(inferred);
            }
        }
        if candidates.is_empty() {
            candidates.push(500);
        }

        let mut chosen: Option<(u16, Option<String>, bool)> = None;
        for status in candidates {
            let (detail, error_code, force_fatal) =
                parse_allowlisted_error_with_truncation(status, Some(body), false, self.key_name);
            let fatal = self.fatal_status(status, error_code.as_deref(), force_fatal);
            if fatal {
                chosen = Some((status, detail, true));
                break;
            }
            if chosen.is_none() {
                chosen = Some((status, detail, false));
            }
        }
        let (status, detail, fatal) = chosen.unwrap_or((500, None, false));
        DataFusionError::External(Box::new(DecisionHttpError {
            provider: self.provider_name().to_owned(),
            status,
            function: function.into(),
            fatal,
            detail,
        }))
    }

    pub async fn send(
        &self,
        request: &DecisionRequest,
        function: &str,
        metrics: &DecisionMetrics,
    ) -> Result<String> {
        let body = self.encode_wire_request(request)?;
        match self
            .send_encoded(body, &request.model, function, metrics, None)
            .await?
        {
            SendOutcome::Response(raw) => Ok(raw),
            SendOutcome::Aborted => {
                datafusion::common::exec_err!("decision request aborted before completion")
            }
        }
    }

    fn is_mandatory_fatal_status(&self, status: u16) -> bool {
        !matches!(
            status,
            200..=299
                | 400
                | 402
                | 403
                | 408
                | 413
                | 429
                | 500
                | 502
                | 503
                | 504
                | 520..=524
                | 529
        )
    }

    pub(crate) async fn send_encoded(
        &self,
        body: Vec<u8>,
        requested_model: &str,
        function: &str,
        metrics: &DecisionMetrics,
        aborted: Option<&AtomicBool>,
    ) -> Result<SendOutcome> {
        if aborted.is_some_and(|flag| flag.load(Ordering::Acquire)) {
            return Ok(SendOutcome::Aborted);
        }
        let key = match &self.auth {
            AuthScheme::None => None,
            AuthScheme::Bearer | AuthScheme::Header(_) => {
                Some(self.api_key.as_ref().ok_or_else(|| {
                    DataFusionError::Execution(self.missing_key_message(function))
                })?)
            }
        };
        let semaphore = self.custom_permits.as_deref().unwrap_or(&HTTP_PERMITS);

        // Acquire the first permit before starting the 60-second execution deadline so
        // tasks queued behind the concurrency limit do not time out before sending.
        let mut permit = Some(semaphore.acquire().await.map_err(|_| {
            DataFusionError::Execution("decisions HTTP admission is closed".into())
        })?);
        if aborted.is_some_and(|flag| flag.load(Ordering::Acquire)) {
            return Ok(SendOutcome::Aborted);
        }

        let last_fatal_status = AtomicU16::new(0);
        let deadline = Instant::now() + REQUEST_TIMEOUT;
        match tokio::time::timeout(
            REQUEST_TIMEOUT,
            self.send_attempts(
                body,
                key.map(String::as_str),
                requested_model,
                function,
                metrics,
                semaphore,
                &mut permit,
                deadline,
                aborted,
                &last_fatal_status,
            ),
        )
        .await
        {
            Ok(Ok(outcome)) => Ok(outcome),
            Ok(Err(error)) => {
                if !is_fatal_error(&error) {
                    let observed_fatal = last_fatal_status.load(Ordering::Acquire);
                    if observed_fatal != 0 {
                        let (base_detail, _) =
                            parse_allowlisted_error(observed_fatal, None, self.key_name);
                        let detail = match base_detail {
                            Some(base) => format!("{base}; subsequent retry attempt failed"),
                            None => "subsequent retry attempt failed".into(),
                        };
                        return Err(DataFusionError::External(Box::new(DecisionHttpError {
                            provider: self.provider_name().to_owned(),
                            status: observed_fatal,
                            function: function.into(),
                            fatal: true,
                            detail: Some(detail),
                        })));
                    }
                }
                Err(error)
            }
            Err(_) => {
                let observed_fatal = last_fatal_status.load(Ordering::Acquire);
                if observed_fatal != 0 {
                    let (base_detail, _) =
                        parse_allowlisted_error(observed_fatal, None, self.key_name);
                    let detail = match base_detail {
                        Some(base) => format!("{base}; exceeded 60 second request deadline"),
                        None => "exceeded 60 second request deadline".into(),
                    };
                    Err(DataFusionError::External(Box::new(DecisionHttpError {
                        provider: self.provider_name().to_owned(),
                        status: observed_fatal,
                        function: function.into(),
                        fatal: true,
                        detail: Some(detail),
                    })))
                } else {
                    Err(DataFusionError::Execution(format!(
                        "{} {function} exceeded its 60 second request deadline",
                        self.provider_name()
                    )))
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    async fn send_attempts<'a>(
        &self,
        body: Vec<u8>,
        key: Option<&str>,
        requested_model: &str,
        function: &str,
        metrics: &DecisionMetrics,
        semaphore: &'a Semaphore,
        initial_permit: &mut Option<tokio::sync::SemaphorePermit<'a>>,
        deadline: Instant,
        aborted: Option<&AtomicBool>,
        last_fatal_status: &AtomicU16,
    ) -> Result<SendOutcome> {
        for attempt in 0..MAX_ATTEMPTS {
            let permit = match initial_permit.take() {
                Some(permit) => permit,
                None => semaphore.acquire().await.map_err(|_| {
                    DataFusionError::Execution("decisions HTTP admission is closed".into())
                })?,
            };
            if aborted.is_some_and(|flag| flag.load(Ordering::Acquire)) {
                return Ok(SendOutcome::Aborted);
            }
            if attempt > 0 {
                metrics.retries.add(1);
            }
            metrics.requests.add(1);
            let mut builder = self
                .client
                .post(&self.endpoint)
                .header(reqwest::header::CONTENT_TYPE, "application/json");
            match (&self.auth, key) {
                (AuthScheme::Bearer, Some(key)) => {
                    builder = builder.bearer_auth(key);
                }
                (AuthScheme::Header(name), Some(key)) => {
                    let mut value = HeaderValue::from_str(key).map_err(|_| {
                        DataFusionError::Plan(format!(
                            "{} contains invalid HTTP header characters",
                            self.key_name
                        ))
                    })?;
                    value.set_sensitive(true);
                    builder = builder.header(name.as_str(), value);
                }
                _ => {}
            }
            for (name, value) in &self.extra_headers {
                builder = builder.header(name, value);
            }
            // Arm the cancellation-safe unpriced guard BEFORE sending so a
            // dropped connection after request transmission, header timeout, or
            // cancelled in-flight future is always accounted as unpriced.
            // Disarm on unbilled connect/builder errors, non-2xx responses, or
            // once pricing is recorded.
            let mut unpriced_guard = UnpricedGuard {
                metrics,
                armed: true,
            };
            let response = match builder.body(body.clone()).send().await {
                Ok(response) => response,
                Err(error) => {
                    if error.is_connect() || error.is_builder() {
                        unpriced_guard.armed = false;
                    }
                    if error.is_connect()
                        && attempt + 1 < MAX_ATTEMPTS
                        && !aborted.is_some_and(|flag| flag.load(Ordering::Acquire))
                    {
                        drop(permit);
                        let base_ms = 100_u64 << attempt;
                        let delay = Duration::from_millis(base_ms + fastrand::u64(0..=base_ms));
                        let remaining = deadline.saturating_duration_since(Instant::now());
                        if delay < remaining {
                            tokio::time::sleep(delay).await;
                            continue;
                        }
                    }
                    let message = format!(
                        "{} {function} request failed ({})",
                        self.provider_name(),
                        transport_error_kind(&error)
                    );
                    return Err(if error.is_builder() {
                        DataFusionError::Plan(message)
                    } else {
                        DataFusionError::Execution(message)
                    });
                }
            };
            let status = response.status().as_u16();
            if response.status().is_success() {
                last_fatal_status.store(0, Ordering::Release);
            } else if self.is_mandatory_fatal_status(status) {
                last_fatal_status.store(status, Ordering::Release);
            }
            let after_header = if !response.status().is_success() {
                response
                    .headers()
                    .get(reqwest::header::RETRY_AFTER)
                    .and_then(|value| value.to_str().ok())
                    .and_then(retry_after)
            } else {
                None
            };
            // OpenRouter documents HTTP 402 with `limit_source = "openrouter_in_flight_budget"`
            // and `Retry-After` as transient; inspect body when 402 carries `Retry-After`
            // unless the caller explicitly overrode `with_retry_statuses`.
            let check_transient_402 = !self.custom_retry_statuses
                && status == 402
                && !self.retries(status)
                && after_header.is_some();
            if (self.retries(status) || check_transient_402) && attempt + 1 < MAX_ATTEMPTS {
                unpriced_guard.armed = false;
                let base_ms = 100_u64 << attempt;
                let backoff = Duration::from_millis(base_ms + fastrand::u64(0..=base_ms));
                let (delay, from_retry_after) = match after_header {
                    Some(after) if after > backoff => (after, true),
                    _ => (backoff, false),
                };
                // For HTTP 400/402/403, fatality depends on the body's allowlisted error code:
                // read and classify a bounded body before retrying so fatal errors are
                // preserved across retries while row-recoverable/transient codes clear any
                // prior fatal status and stay recoverable.
                let (retry_detail, retry_error_code, retry_force_fatal) =
                    if matches!(status, 400 | 402 | 403) {
                        let (detail, code, force_fatal) = self
                            .read_and_classify_error_body(response, status, deadline)
                            .await;
                        let is_fatal = self.fatal_status(status, code.as_deref(), force_fatal);
                        if is_fatal {
                            last_fatal_status.store(status, Ordering::Release);
                        } else {
                            last_fatal_status.store(0, Ordering::Release);
                        }
                        if check_transient_402 && is_fatal {
                            drop(permit);
                            return Err(DataFusionError::External(Box::new(DecisionHttpError {
                                provider: self.provider_name().to_owned(),
                                status,
                                function: function.into(),
                                fatal: true,
                                detail,
                            })));
                        }
                        (detail, code, force_fatal)
                    } else {
                        drop(response);
                        (None, None, false)
                    };
                drop(permit);
                if aborted.is_some_and(|flag| flag.load(Ordering::Acquire)) {
                    return Ok(SendOutcome::Aborted);
                }
                let remaining = deadline.saturating_duration_since(Instant::now());
                if delay >= remaining {
                    let reason = if from_retry_after {
                        "Retry-After"
                    } else {
                        "retry backoff"
                    };
                    let base_detail = retry_detail
                        .or_else(|| parse_allowlisted_error(status, None, self.key_name).0);
                    let detail = match base_detail {
                        Some(base) => {
                            format!("{base}; {reason} exceeds the 60 second request deadline")
                        }
                        None => format!("{reason} exceeds the 60 second request deadline"),
                    };
                    return Err(DataFusionError::External(Box::new(DecisionHttpError {
                        provider: self.provider_name().to_owned(),
                        status,
                        function: function.into(),
                        fatal: self.fatal_status(
                            status,
                            retry_error_code.as_deref(),
                            retry_force_fatal,
                        ),
                        detail: Some(detail),
                    })));
                }
                tokio::time::sleep(delay).await;
                continue;
            }
            if !response.status().is_success() {
                unpriced_guard.armed = false;
                let (detail, error_code, force_fatal) = self
                    .read_and_classify_error_body(response, status, deadline)
                    .await;
                drop(permit);
                let fatal = self.fatal_status(status, error_code.as_deref(), force_fatal);
                if matches!(status, 400 | 402 | 403) {
                    if fatal {
                        last_fatal_status.store(status, Ordering::Release);
                    } else {
                        last_fatal_status.store(0, Ordering::Release);
                    }
                }
                return Err(DataFusionError::External(Box::new(DecisionHttpError {
                    provider: self.provider_name().to_owned(),
                    status,
                    function: function.into(),
                    fatal,
                    detail,
                })));
            }
            let mut raw_bytes = Vec::new();
            let mut stream = response.bytes_stream();
            while let Some(chunk) = stream.next().await {
                let chunk = chunk.map_err(|_| {
                    DataFusionError::Execution(format!(
                        "could not read {} response",
                        self.provider_name()
                    ))
                })?;
                if chunk.len() > self.max_response_bytes.saturating_sub(raw_bytes.len()) {
                    return Err(DataFusionError::Execution(format!(
                        "{} response exceeds the local {}-byte JSON limit",
                        self.provider_name(),
                        self.max_response_bytes
                    )));
                }
                raw_bytes.extend_from_slice(&chunk);
            }
            drop(permit);
            let raw = String::from_utf8(raw_bytes).map_err(|_| {
                DataFusionError::Execution(format!(
                    "{} response is not valid UTF-8",
                    self.provider_name()
                ))
            })?;
            unpriced_guard.armed = false;
            record_usage(&raw, requested_model, metrics, self.pricing);
            return Ok(SendOutcome::Response(raw));
        }
        datafusion::common::exec_err!("{} retry budget exhausted", self.provider_name())
    }

    /// Read a bounded error response body within the request deadline (capped at
    /// 5 seconds) and extract strictly allowlisted diagnostics and error codes.
    async fn read_and_classify_error_body(
        &self,
        response: reqwest::Response,
        status: u16,
        deadline: Instant,
    ) -> (Option<String>, Option<String>, bool) {
        let read_budget = deadline
            .saturating_duration_since(Instant::now())
            .min(Duration::from_secs(5));
        let read_result = match tokio::time::timeout(
            read_budget,
            read_bounded_body(response, MAX_ERROR_BODY_BYTES),
        )
        .await
        {
            Ok(res) => res,
            Err(_) => Err("error response body timed out"),
        };
        match read_result {
            Ok((bytes, truncated)) => parse_allowlisted_error_with_truncation(
                status,
                Some(&bytes),
                truncated,
                self.key_name,
            ),
            Err(read_err) => {
                let (base_detail, code, force_fatal) =
                    parse_allowlisted_error_with_truncation(status, None, false, self.key_name);
                let combined = match base_detail {
                    Some(base) => format!("{base}; {read_err}"),
                    None => read_err.to_owned(),
                };
                (Some(combined), code, force_fatal)
            }
        }
    }
}

pub(crate) enum SendOutcome {
    Response(String),
    Aborted,
}

pub(crate) fn is_fatal_error(error: &DataFusionError) -> bool {
    match error.find_root() {
        DataFusionError::Execution(_) => false,
        DataFusionError::External(err) => err
            .downcast_ref::<DecisionHttpError>()
            .is_some_and(|e| e.fatal),
        // Resource, planning, and engine errors are not failed decisions and
        // must never be hidden by the row-level null policy.
        _ => true,
    }
}

struct UnpricedGuard<'a> {
    metrics: &'a DecisionMetrics,
    armed: bool,
}

impl Drop for UnpricedGuard<'_> {
    fn drop(&mut self) {
        if self.armed {
            self.metrics.unpriced_requests.add(1);
        }
    }
}

fn transport_error_kind(error: &reqwest::Error) -> &'static str {
    if error.is_timeout() {
        "timed out"
    } else if error.is_connect() {
        "connection failed"
    } else if error.is_redirect() {
        "redirects are disabled"
    } else if error.is_builder() {
        "invalid HTTP request configuration"
    } else {
        "transport error"
    }
}

async fn read_bounded_body(
    response: reqwest::Response,
    limit: usize,
) -> std::result::Result<(Vec<u8>, bool), &'static str> {
    let mut out = Vec::new();
    let mut truncated = false;
    let mut stream = response.bytes_stream();
    while let Some(chunk) = stream.next().await {
        let chunk = chunk.map_err(|_| "error response stream interrupted")?;
        if chunk.is_empty() {
            continue;
        }
        let remaining = limit.saturating_sub(out.len());
        if remaining == 0 {
            truncated = true;
            break;
        }
        if chunk.len() > remaining {
            out.extend_from_slice(&chunk[..remaining]);
            truncated = true;
            break;
        }
        out.extend_from_slice(&chunk);
    }
    Ok((out, truncated))
}

/// Extract strictly allowlisted, zero-leak structured provider diagnostics.
///
/// Arbitrary server-supplied free text (`error.message`, `detail` strings,
/// `ValidationError.msg`, `ValidationError.input`, raw HTML/text) is NEVER
/// echoed into SQL errors so API keys and customer row data cannot leak.
fn parse_allowlisted_error(
    status: u16,
    body: Option<&[u8]>,
    key_name: &str,
) -> (Option<String>, Option<String>) {
    let (detail, code, _) = parse_allowlisted_error_with_truncation(status, body, false, key_name);
    (detail, code)
}

fn parse_allowlisted_error_with_truncation(
    status: u16,
    body: Option<&[u8]>,
    truncated: bool,
    key_name: &str,
) -> (Option<String>, Option<String>, bool) {
    use crate::json_value::{
        array_has_non_empty_string, extract_all_object_fields, extract_array_elements,
        extract_array_elements_prefix, for_each_array_element, is_non_empty_json_string,
        is_valid_json, is_valid_json_prefix, parse_json_str_slice, parse_json_u64_slice,
        valid_utf8_prefix, FieldSlice,
    };

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum SignalKind {
        Absent,
        Recoverable(&'static str),
        /// Generic gRPC HTTP 400 status (`INVALID_ARGUMENT`): fatal on its own,
        /// but yields to a more specific row-recoverable code in a sibling field.
        Neutral(&'static str),
        /// Explicit fatal code/status (recognized allowlisted identifier, or any
        /// unrecognized/truncated non-empty string signal).
        Fatal(Option<&'static str>),
    }

    fn classify_signal(field: FieldSlice<'_>, allow_neutral_status: bool) -> SignalKind {
        match field {
            FieldSlice::Truncated(raw) => {
                // Present-but-incomplete explicit string signal (e.g. truncated
                // mid-`"PERMISSION_DENIED` or right after `:`) fails closed.
                let trimmed = raw.trim_start();
                if trimmed.is_empty() || trimmed.starts_with('"') {
                    SignalKind::Fatal(None)
                } else {
                    SignalKind::Absent
                }
            }
            FieldSlice::Complete(slice) => {
                if !is_non_empty_json_string(slice) {
                    // Numeric HTTP codes (e.g. `403`), null, and empty/whitespace strings
                    // are not explicit string error codes or statuses.
                    return SignalKind::Absent;
                }
                match parse_json_str_slice(slice)
                    .as_deref()
                    .and_then(allowlisted_code)
                {
                    Some(code) if ROW_RECOVERABLE_CODES.contains(&code) => {
                        SignalKind::Recoverable(code)
                    }
                    Some("INVALID_ARGUMENT") if allow_neutral_status => {
                        SignalKind::Neutral("INVALID_ARGUMENT")
                    }
                    Some(code) => SignalKind::Fatal(Some(code)),
                    None => SignalKind::Fatal(None),
                }
            }
        }
    }

    fn is_generic_fatal_code(code: &str) -> bool {
        matches!(
            code,
            "PERMISSION_DENIED"
                | "permission_denied"
                | "UNAUTHENTICATED"
                | "authentication"
                | "FAILED_PRECONDITION"
                | "failed_precondition"
                | "INVALID_ARGUMENT"
                | "invalid_request"
                | "payment_required"
                | "rate_limit_exceeded"
                | "too_many_requests"
                | "RESOURCE_EXHAUSTED"
                | "NOT_FOUND"
                | "not_found"
                | "INTERNAL"
                | "api_error"
                | "UNAVAILABLE"
                | "service_unavailable"
                | "DEADLINE_EXCEEDED"
                | "deadline_exceeded"
        )
    }

    fn combine_signal(current: SignalKind, next: SignalKind) -> SignalKind {
        match (current, next) {
            (SignalKind::Fatal(Some(cur)), SignalKind::Fatal(Some(nxt)))
                if is_generic_fatal_code(cur) && !is_generic_fatal_code(nxt) =>
            {
                SignalKind::Fatal(Some(nxt))
            }
            (SignalKind::Fatal(Some(c)), _) => SignalKind::Fatal(Some(c)),
            (SignalKind::Fatal(None), SignalKind::Fatal(Some(c))) => SignalKind::Fatal(Some(c)),
            (SignalKind::Fatal(None), _) => SignalKind::Fatal(None),
            (_, SignalKind::Fatal(opt)) => SignalKind::Fatal(opt),
            (SignalKind::Recoverable(c), _) => SignalKind::Recoverable(c),
            (_, SignalKind::Recoverable(c)) => SignalKind::Recoverable(c),
            (SignalKind::Neutral(c), _) => SignalKind::Neutral(c),
            (_, SignalKind::Neutral(c)) => SignalKind::Neutral(c),
            (SignalKind::Absent, SignalKind::Absent) => SignalKind::Absent,
        }
    }

    let text = body.and_then(|bytes| {
        let s = valid_utf8_prefix(bytes, truncated)?;
        let valid = if truncated {
            is_valid_json_prefix(s)
        } else {
            is_valid_json(s)
        };
        valid.then_some(s)
    });

    // Extract known structured signals (allowlisted ASCII identifiers only)
    // iteratively across all occurrences (preventing duplicate-key bypasses)
    // without recursing into arbitrary sibling fields (`metadata.raw`, `detail.input`).
    let mut explicit_sig = SignalKind::Absent;
    let mut inferred_moderation = false;
    let mut accepted_types: Option<String> = None;
    let mut validation_summary: Option<String> = None;

    if let Some(text) = text {
        let array_elems: for<'a> fn(&'a str, usize) -> Option<Vec<&'a str>> = if truncated {
            extract_array_elements_prefix
        } else {
            extract_array_elements
        };
        for error_field in extract_all_object_fields(text, "error", truncated) {
            let error = error_field.as_str();
            for code_field in extract_all_object_fields(error, "code", truncated) {
                explicit_sig = combine_signal(explicit_sig, classify_signal(code_field, false));
            }
            for status_field in extract_all_object_fields(error, "status", truncated) {
                explicit_sig = combine_signal(explicit_sig, classify_signal(status_field, true));
            }
            // Google RPC error responses (e.g. invalid API key returning HTTP 400
            // INVALID_ARGUMENT or 403 PERMISSION_DENIED) place specific reasons like
            // `API_KEY_INVALID` or `FREE_TIER_VERIFICATION_REQUIRED` in `error.details[].reason`.
            // Stream through ALL detail items in O(1) memory (bounded by the 1 MiB body cap).
            for details_field in extract_all_object_fields(error, "details", truncated) {
                for_each_array_element(details_field.as_str(), truncated, |item| {
                    for reason_field in extract_all_object_fields(item, "reason", truncated) {
                        match reason_field {
                            FieldSlice::Complete(slice) => {
                                if let Some(known) = parse_json_str_slice(slice)
                                    .as_deref()
                                    .and_then(allowlisted_code)
                                {
                                    let sig = if ROW_RECOVERABLE_CODES.contains(&known) {
                                        SignalKind::Recoverable(known)
                                    } else {
                                        SignalKind::Fatal(Some(known))
                                    };
                                    explicit_sig = combine_signal(explicit_sig, sig);
                                }
                            }
                            FieldSlice::Truncated(raw) => {
                                let trimmed = raw.trim_start();
                                if trimmed.is_empty() || trimmed.starts_with('"') {
                                    explicit_sig =
                                        combine_signal(explicit_sig, SignalKind::Fatal(None));
                                }
                            }
                        }
                    }
                });
            }
            for meta_field in extract_all_object_fields(error, "metadata", truncated) {
                let meta = meta_field.as_str();
                for err_type_field in extract_all_object_fields(meta, "error_type", truncated) {
                    match err_type_field {
                        FieldSlice::Complete(slice) => {
                            if let Some(known) = parse_json_str_slice(slice)
                                .as_deref()
                                .and_then(allowlisted_code)
                            {
                                let sig = if ROW_RECOVERABLE_CODES.contains(&known) {
                                    SignalKind::Recoverable(known)
                                } else {
                                    SignalKind::Fatal(Some(known))
                                };
                                explicit_sig = combine_signal(explicit_sig, sig);
                            }
                        }
                        FieldSlice::Truncated(raw) => {
                            let trimmed = raw.trim_start();
                            if trimmed.is_empty() || trimmed.starts_with('"') {
                                explicit_sig =
                                    combine_signal(explicit_sig, SignalKind::Fatal(None));
                            }
                        }
                    }
                }
                for limit_field in extract_all_object_fields(meta, "limit_source", truncated) {
                    match limit_field {
                        FieldSlice::Complete(slice) => {
                            if let Some(known) = parse_json_str_slice(slice)
                                .as_deref()
                                .and_then(allowlisted_limit_source)
                            {
                                let sig = if known == "openrouter_in_flight_budget" {
                                    SignalKind::Recoverable(known)
                                } else {
                                    SignalKind::Fatal(Some(known))
                                };
                                explicit_sig = combine_signal(explicit_sig, sig);
                            }
                        }
                        FieldSlice::Truncated(raw) => {
                            let trimmed = raw.trim_start();
                            if trimmed.is_empty() || trimmed.starts_with('"') {
                                explicit_sig =
                                    combine_signal(explicit_sig, SignalKind::Fatal(None));
                            }
                        }
                    }
                }
                let has_reasons = extract_all_object_fields(meta, "reasons", truncated)
                    .into_iter()
                    .any(|f| array_has_non_empty_string(f.as_str()));
                let has_flagged = extract_all_object_fields(meta, "flagged_input", truncated)
                    .into_iter()
                    .any(|f| is_non_empty_json_string(f.as_str()));
                if status == 403 && (has_reasons || has_flagged) {
                    inferred_moderation = true;
                }
                if let Some(items) =
                    extract_all_object_fields(meta, "accepted_question_types", truncated)
                        .into_iter()
                        .last()
                        .and_then(|f| extract_array_elements(f.as_str(), 40))
                {
                    let mut safe_types: Vec<&'static str> = Vec::new();
                    let mut filtered_out: usize = 0;
                    for item in items {
                        if let Some(raw) = parse_json_str_slice(item) {
                            if let Some(known) = allowlisted_question_type(&raw) {
                                if safe_types.len() < 20 {
                                    safe_types.push(known);
                                }
                            } else {
                                filtered_out += 1;
                            }
                        }
                    }
                    if !safe_types.is_empty() || filtered_out > 0 {
                        let mut summary = safe_types.join(", ");
                        if filtered_out > 0 {
                            if !summary.is_empty() {
                                summary.push_str(", ");
                            }
                            summary.push_str(&format!("and {filtered_out} other type(s)"));
                        }
                        accepted_types = Some(summary);
                    }
                }
            }
        }
        for detail_field in extract_all_object_fields(text, "detail", truncated) {
            let trimmed = detail_field.as_str().trim_start();
            if trimmed.starts_with('{') {
                for code_field in extract_all_object_fields(trimmed, "code", truncated) {
                    explicit_sig = combine_signal(explicit_sig, classify_signal(code_field, false));
                }
            } else if trimmed.starts_with('[') {
                if let Some(items) = array_elems(trimmed, 3) {
                    let parts: Vec<String> = items
                        .into_iter()
                        .filter_map(|item| {
                            let err_type = extract_all_object_fields(item, "type", truncated)
                                .into_iter()
                                .last()
                                .and_then(|f| parse_json_str_slice(f.as_str()))
                                .map(|s| allowlisted_validation_type(&s))?;
                            let loc = extract_all_object_fields(item, "loc", truncated)
                                .into_iter()
                                .last()
                                .and_then(|f| extract_array_elements(f.as_str(), 6))
                                .map(|locs| {
                                    locs.into_iter()
                                        .map(|part| {
                                            if let Some(s) = parse_json_str_slice(part) {
                                                if is_known_schema_loc(&s) {
                                                    return s;
                                                }
                                            } else if let Some(n) = parse_json_u64_slice(part) {
                                                return n.to_string();
                                            }
                                            "<key>".into()
                                        })
                                        .collect::<Vec<_>>()
                                        .join(".")
                                })
                                .filter(|s| !s.is_empty());
                            Some(match loc {
                                Some(loc) => format!("{loc} ({err_type})"),
                                None => err_type.to_owned(),
                            })
                        })
                        .collect();
                    if !parts.is_empty() {
                        validation_summary = Some(parts.join("; "));
                    }
                }
            }
        }
    }

    let final_sig = if inferred_moderation && explicit_sig == SignalKind::Absent {
        SignalKind::Recoverable("moderation")
    } else {
        explicit_sig
    };
    let force_fatal = matches!(final_sig, SignalKind::Fatal(_));
    let primary_code: Option<&'static str> = match final_sig {
        SignalKind::Fatal(opt) => opt,
        SignalKind::Recoverable(code) | SignalKind::Neutral(code) => Some(code),
        SignalKind::Absent => None,
    };
    let mut parts = Vec::new();
    if let Some(code) = primary_code {
        parts.push(format!("[{code}] {}", explain_known_code(code, key_name)));
    } else {
        match status {
            300..=399 => parts.push(
                "unexpected redirect (redirects are disabled); check the configured endpoint URL"
                    .into(),
            ),
            400 => parts.push(
                "server rejected the request; check the model id, question types, and provider limits"
                    .into(),
            ),
            401 => parts.push(format!("unauthorized; check {key_name}")),
            402 => parts.push("payment required; check account billing or credits".into()),
            403 => parts.push(format!(
                "forbidden; check {key_name} permissions or account billing"
            )),
            404 => parts.push("endpoint or model not found".into()),
            405 => parts.push("method not allowed; check the configured endpoint path".into()),
            408 | 522 | 524 => parts.push("upstream request timed out".into()),
            413 => parts.push("request payload too large for server limit".into()),
            415 => parts.push("unsupported media type or content encoding".into()),
            422 => parts.push("request failed server schema validation".into()),
            429 => parts.push("rate limit or quota exceeded; retry later or lower concurrency".into()),
            501 => parts.push("server does not implement this endpoint or request".into()),
            500..=599 => parts.push("upstream server error".into()),
            _ => parts.push("unexpected HTTP error response".into()),
        }
    }
    if let Some(summary) = validation_summary {
        parts.push(format!("at {summary}"));
    }
    if let Some(accepted) = accepted_types {
        parts.push(format!("(accepted question types: {accepted})"));
    }

    let detail = if parts.is_empty() {
        None
    } else {
        Some(parts.join(" "))
    };
    (detail, primary_code.map(str::to_owned), force_fatal)
}

fn allowlisted_limit_source(raw: &str) -> Option<&'static str> {
    match raw {
        "openrouter_guardrail_budget" => Some("openrouter_guardrail_budget"),
        "openrouter_key_limit" => Some("openrouter_key_limit"),
        "openrouter_workspace_budget" => Some("openrouter_workspace_budget"),
        "openrouter_credits" => Some("openrouter_credits"),
        "openrouter_in_flight_budget" => Some("openrouter_in_flight_budget"),
        "openrouter_guardrail_rate_limit" => Some("openrouter_guardrail_rate_limit"),
        "openrouter_new_account" => Some("openrouter_new_account"),
        _ => None,
    }
}

fn allowlisted_code(raw: &str) -> Option<&'static str> {
    match raw {
        "safety" => Some("safety"),
        "prohibited_content" => Some("prohibited_content"),
        "blocklist" => Some("blocklist"),
        "image_safety" => Some("image_safety"),
        "image_prohibited_content" => Some("image_prohibited_content"),
        "image_recitation" => Some("image_recitation"),
        "image_other" => Some("image_other"),
        "content_blocked" => Some("content_blocked"),
        "content_policy_violation" => Some("content_policy_violation"),
        "refusal" => Some("refusal"),
        "recitation" => Some("recitation"),
        "language" => Some("language"),
        "spii" => Some("spii"),
        "max_tokens_exceeded" => Some("max_tokens_exceeded"),
        "context_length_exceeded" => Some("context_length_exceeded"),
        "string_too_long" => Some("string_too_long"),
        "request_too_large" => Some("request_too_large"),
        "unknown_model" => Some("unknown_model"),
        "model_not_found" => Some("model_not_found"),
        "not_found" => Some("not_found"),
        "moderation" => Some("moderation"),
        "flagged" => Some("flagged"),
        "invalid_request" => Some("invalid_request"),
        "parameter_unknown" => Some("parameter_unknown"),
        "out_of_range" => Some("out_of_range"),
        "unimplemented" => Some("unimplemented"),
        "authentication" => Some("authentication"),
        "payment_required" => Some("payment_required"),
        "permission_denied" => Some("permission_denied"),
        "quota_exceeded" => Some("quota_exceeded"),
        "rate_limit_exceeded" => Some("rate_limit_exceeded"),
        "too_many_requests" => Some("too_many_requests"),
        "failed_precondition" => Some("failed_precondition"),
        "api_error" => Some("api_error"),
        "service_unavailable" => Some("service_unavailable"),
        "deadline_exceeded" => Some("deadline_exceeded"),
        "API_KEY_INVALID" => Some("API_KEY_INVALID"),
        "INVALID_ARGUMENT" => Some("INVALID_ARGUMENT"),
        "UNAUTHENTICATED" => Some("UNAUTHENTICATED"),
        "PERMISSION_DENIED" => Some("PERMISSION_DENIED"),
        "FREE_TIER_VERIFICATION_REQUIRED" => Some("FREE_TIER_VERIFICATION_REQUIRED"),
        "NOT_FOUND" => Some("NOT_FOUND"),
        "RESOURCE_EXHAUSTED" => Some("RESOURCE_EXHAUSTED"),
        "FAILED_PRECONDITION" => Some("FAILED_PRECONDITION"),
        "INTERNAL" => Some("INTERNAL"),
        "UNAVAILABLE" => Some("UNAVAILABLE"),
        "DEADLINE_EXCEEDED" => Some("DEADLINE_EXCEEDED"),
        _ => None,
    }
}

fn explain_known_code(code: &str, key_name: &str) -> String {
    match code {
        "safety"
        | "prohibited_content"
        | "blocklist"
        | "image_safety"
        | "image_prohibited_content"
        | "content_blocked"
        | "content_policy_violation"
        | "moderation"
        | "flagged" => "input blocked by provider content safety policy".into(),
        "image_other" => "request blocked by provider image policy".into(),
        "refusal" => "provider refused request due to content policy".into(),
        "language" => "request blocked due to unsupported language".into(),
        "recitation" | "image_recitation" => {
            "response blocked due to copyrighted recitation policy".into()
        }
        "spii" => "input blocked due to sensitive personal information (SPII) policy".into(),
        "max_tokens_exceeded"
        | "context_length_exceeded"
        | "string_too_long"
        | "request_too_large" => "request exceeded the model's context length or size limit".into(),
        "unknown_model" | "model_not_found" | "not_found" | "NOT_FOUND" => {
            "model or endpoint was not found".into()
        }
        "UNAUTHENTICATED" | "API_KEY_INVALID" | "authentication" => {
            format!("authentication failed; check {key_name}")
        }
        "payment_required" | "openrouter_credits" => {
            "payment required; check account billing or credits".into()
        }
        "openrouter_in_flight_budget" => {
            "provider transient in-flight budget reached; retry later or lower concurrency".into()
        }
        "openrouter_guardrail_budget" | "openrouter_key_limit" | "openrouter_workspace_budget" => {
            format!("provider spending limit or guardrail budget reached; check {key_name} limits or account credits")
        }
        "openrouter_guardrail_rate_limit" | "openrouter_new_account" => {
            "provider guardrail or new-account rate limit reached; retry later or lower concurrency"
                .into()
        }
        "PERMISSION_DENIED" | "permission_denied" => {
            format!("permission denied; check {key_name} permissions or account billing")
        }
        "FREE_TIER_VERIFICATION_REQUIRED" => {
            "account requires verification or paid billing enabled".into()
        }
        "quota_exceeded" => "account quota exceeded; check billing or quota limits".into(),
        "rate_limit_exceeded" | "too_many_requests" => {
            "rate limit exceeded; retry later or lower concurrency".into()
        }
        "RESOURCE_EXHAUSTED" => "rate limit or quota exhausted".into(),
        "FAILED_PRECONDITION" | "failed_precondition" => {
            "account, billing, or region precondition failed".into()
        }
        "parameter_unknown" => "request included an unrecognized parameter".into(),
        "out_of_range" => "request parameter was out of range".into(),
        "unimplemented" => "server does not implement this endpoint or request".into(),
        "INVALID_ARGUMENT" | "invalid_request" => "server rejected request arguments".into(),
        "INTERNAL"
        | "api_error"
        | "UNAVAILABLE"
        | "service_unavailable"
        | "DEADLINE_EXCEEDED"
        | "deadline_exceeded" => "provider temporarily unavailable".into(),
        _ => "provider error".into(),
    }
}

pub(crate) fn allowlisted_question_type(raw: &str) -> Option<&'static str> {
    match raw {
        "noul" => Some("noul"),
        "choice" => Some("choice"),
        "score" => Some("score"),
        "box" => Some("box"),
        "predicate" => Some("predicate"),
        "multi_choice" => Some("multi_choice"),
        "extract_number" => Some("extract_number"),
        "extract_text" => Some("extract_text"),
        "extract_date" => Some("extract_date"),
        "extract_time" => Some("extract_time"),
        "extract_datetime" => Some("extract_datetime"),
        "extract_duration" => Some("extract_duration"),
        "extract_estimate" => Some("extract_estimate"),
        "extract_forecast" => Some("extract_forecast"),
        "multi_extract_text" => Some("multi_extract_text"),
        "multi_extract_number" => Some("multi_extract_number"),
        "multi_extract_date" => Some("multi_extract_date"),
        "refusal" => Some("refusal"),
        _ => None,
    }
}

fn allowlisted_validation_type(raw: &str) -> &'static str {
    match raw {
        "missing" => "missing",
        "string_type" => "string_type",
        "dict_type" => "dict_type",
        "list_type" => "list_type",
        "value_error" => "value_error",
        "extra_forbidden" => "extra_forbidden",
        "too_short" => "too_short",
        "too_long" => "too_long",
        "literal_error" => "literal_error",
        "model_type" => "model_type",
        "json_invalid" => "json_invalid",
        "int_parsing" => "int_parsing",
        "float_parsing" => "float_parsing",
        "bool_parsing" => "bool_parsing",
        "string_too_short" => "string_too_short",
        "string_too_long" => "string_too_long",
        "string_pattern_mismatch" => "string_pattern_mismatch",
        "less_than" => "less_than",
        "greater_than" => "greater_than",
        "less_than_equal" => "less_than_equal",
        "greater_than_equal" => "greater_than_equal",
        _ => "validation_error",
    }
}

fn is_known_schema_loc(segment: &str) -> bool {
    matches!(
        segment,
        "body"
            | "query"
            | "header"
            | "model"
            | "state"
            | "input"
            | "questions"
            | "type"
            | "instructions"
            | "criteria"
            | "assets"
            | "noul"
            | "choice"
            | "score"
            | "box"
            | "true"
            | "false"
            | "true_description"
            | "false_description"
    )
}

/// Sanitize and bound any user- or provider-supplied label inserted into an error message.
pub(crate) fn bounded_label(text: &str) -> String {
    let cleaned: String = text
        .chars()
        .map(|ch| if ch.is_control() { ' ' } else { ch })
        .collect();
    let collapsed = cleaned.split_whitespace().collect::<Vec<_>>().join(" ");
    let mut chars = collapsed.chars();
    let head: String = chars.by_ref().take(MAX_LABEL_CHARS).collect();
    if chars.next().is_some() {
        format!("{head}…")
    } else {
        head
    }
}

pub(crate) fn validate_question_extra_fields(key: &str, question: &DecisionQuestion) -> Result<()> {
    if question.extra.is_empty() {
        return Ok(());
    }
    if question.r#type.is_noul_like()
        || matches!(
            question.r#type,
            DecisionQuestionType::Choice | DecisionQuestionType::Score
        )
    {
        let names = question
            .extra
            .keys()
            .take(5)
            .map(|name| format!("'{}'", bounded_label(name)))
            .collect::<Vec<_>>()
            .join(", ");
        return datafusion::common::exec_err!(
            "question '{}' ({}) contains unknown field(s): {names} (allowed fields: type, instructions, criteria)",
            bounded_label(key),
            question.r#type
        );
    }
    Ok(())
}

pub(crate) fn validate_noul_criteria(criteria: Option<&Value>, label: &str) -> Result<()> {
    let Some(criteria) = criteria else {
        return Ok(());
    };
    let Some(map) = criteria.as_object() else {
        return datafusion::common::exec_err!(
            "{label} criteria must be a JSON object with true_description/false_description (or true/false) keys, or SQL NULL"
        );
    };
    for key in map.keys() {
        if !matches!(
            key.as_str(),
            "true_description" | "false_description" | "true" | "false"
        ) {
            return datafusion::common::exec_err!(
                "{label} criteria contains unknown key '{}'; allowed keys are 'true_description', 'false_description', 'true', and 'false'",
                bounded_label(key)
            );
        }
    }
    if map.contains_key("true") && map.contains_key("true_description") {
        return datafusion::common::exec_err!(
            "{label} criteria cannot specify both 'true' and 'true_description'"
        );
    }
    if map.contains_key("false") && map.contains_key("false_description") {
        return datafusion::common::exec_err!(
            "{label} criteria cannot specify both 'false' and 'false_description'"
        );
    }
    Ok(())
}

fn validate_google_question_key(key: &str, provider_name: &str) -> Result<()> {
    let valid = !key.is_empty()
        && key.len() <= 64
        && key
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || byte == b'_' || byte == b'-');
    if !valid {
        return datafusion::common::exec_err!(
            "question key '{}' is invalid for {provider_name}: keys must be 1..=64 ASCII characters matching [A-Za-z0-9_-]+",
            bounded_label(key)
        );
    }
    Ok(())
}

fn validate_google_option_key(key: &str, provider_name: &str) -> Result<()> {
    let char_count = key.chars().count();
    let byte_len = key.len();
    let starts_or_ends_with_space = key.starts_with(' ') || key.ends_with(' ');
    let has_forbidden_char = key
        .chars()
        .any(|ch| ch.is_control() || (ch.is_whitespace() && ch != ' '));
    if char_count == 0
        || char_count > 128
        || byte_len > 512
        || starts_or_ends_with_space
        || has_forbidden_char
    {
        return datafusion::common::exec_err!(
            "choice option key '{}' is invalid for {provider_name}: option keys must be 1..=128 characters (<= 512 UTF-8 bytes) with no leading/trailing spaces, control characters, or non-ASCII whitespace",
            bounded_label(key)
        );
    }
    Ok(())
}

fn looks_like_google_content_block(value: &Value) -> bool {
    value.as_object().is_some_and(|obj| {
        matches!(
            obj.get("type").and_then(Value::as_str),
            Some("text" | "image" | "audio" | "video" | "document")
        )
    })
}

fn validate_google_content_block(value: &Value, provider_name: &str) -> Result<()> {
    let Some(obj) = value.as_object() else {
        return datafusion::common::exec_err!(
            "{provider_name} multimodal content block must be a JSON object"
        );
    };
    let Some(kind) = obj.get("type").and_then(Value::as_str) else {
        return datafusion::common::exec_err!(
            "{provider_name} multimodal content block must have a string 'type' field"
        );
    };
    match kind {
        "text" => {
            for key in obj.keys() {
                if !matches!(key.as_str(), "type" | "text") {
                    return datafusion::common::exec_err!(
                        "{provider_name} text content block contains unsupported field '{}'",
                        bounded_label(key)
                    );
                }
            }
            match obj.get("text").and_then(Value::as_str) {
                Some(text) if !text.is_empty() => Ok(()),
                _ => datafusion::common::exec_err!(
                    "{provider_name} text content block requires a non-empty string 'text' field"
                ),
            }
        }
        "image" | "audio" | "video" | "document" => {
            let allowed_keys: &[&str] = match kind {
                "image" | "video" => &["type", "data", "uri", "mime_type", "resolution"],
                "audio" => &["type", "data", "uri", "mime_type"],
                "document" => &[
                    "type",
                    "data",
                    "uri",
                    "mime_type",
                    "resolution",
                    "processing",
                ],
                _ => unreachable!(),
            };
            for key in obj.keys() {
                if !allowed_keys.contains(&key.as_str()) {
                    return datafusion::common::exec_err!(
                        "{provider_name} {kind} content block contains unsupported field '{}'",
                        bounded_label(key)
                    );
                }
            }
            let has_data_key = obj.contains_key("data");
            let has_uri_key = obj.contains_key("uri");
            if has_data_key == has_uri_key {
                return datafusion::common::exec_err!(
                    "{provider_name} {kind} content block requires exactly one of 'data' or 'uri'"
                );
            }
            if has_data_key {
                if obj
                    .get("data")
                    .and_then(Value::as_str)
                    .is_none_or(str::is_empty)
                {
                    return datafusion::common::exec_err!(
                        "{provider_name} {kind} content block 'data' must be a non-empty string"
                    );
                }
            } else if obj
                .get("uri")
                .and_then(Value::as_str)
                .is_none_or(str::is_empty)
            {
                return datafusion::common::exec_err!(
                    "{provider_name} {kind} content block 'uri' must be a non-empty string"
                );
            }
            let Some(mime) = obj.get("mime_type").and_then(Value::as_str) else {
                return datafusion::common::exec_err!(
                    "{provider_name} {kind} content block requires a string 'mime_type'"
                );
            };
            if mime.trim().is_empty() || mime.eq_ignore_ascii_case("application/octet-stream") {
                return datafusion::common::exec_err!(
                    "{provider_name} {kind} content block requires a specific 'mime_type'"
                );
            }
            if kind == "document" && mime != "application/pdf" {
                return datafusion::common::exec_err!(
                    "{provider_name} document content block requires mime_type 'application/pdf'"
                );
            }
            if let Some(res) = obj.get("resolution") {
                let Some(res_str) = res.as_str() else {
                    return datafusion::common::exec_err!(
                        "{provider_name} {kind} content block 'resolution' must be a string"
                    );
                };
                let valid = match kind {
                    "image" => matches!(res_str, "low" | "medium" | "high" | "ultra_high"),
                    "video" | "document" => matches!(res_str, "low" | "medium" | "high"),
                    _ => false,
                };
                if !valid {
                    return datafusion::common::exec_err!(
                        "{provider_name} {kind} content block has unsupported resolution '{}'",
                        bounded_label(res_str)
                    );
                }
            }
            Ok(())
        }
        other => datafusion::common::exec_err!(
            "{provider_name} does not support content block type '{}'",
            bounded_label(other)
        ),
    }
}

fn validate_google_multimodal_input(input: &Value, provider_name: &str) -> Result<()> {
    match input {
        Value::String(_) => Ok(()),
        Value::Object(_) if looks_like_google_content_block(input) => {
            validate_google_content_block(input, provider_name)
        }
        Value::Array(items) if items.iter().any(looks_like_google_content_block) => {
            for item in items {
                validate_google_content_block(item, provider_name)?;
            }
            Ok(())
        }
        _ => Ok(()),
    }
}

fn is_validated_google_multimodal_input(input: &Value) -> bool {
    match input {
        Value::Object(_) => looks_like_google_content_block(input),
        Value::Array(items) => {
            !items.is_empty() && items.iter().all(looks_like_google_content_block)
        }
        _ => false,
    }
}

fn validate_google_instructions(
    key: &str,
    instructions: &Value,
    provider_name: &str,
) -> Result<()> {
    let check_block = |block: &Value| -> Result<()> {
        let Some(obj) = block.as_object() else {
            return Ok(());
        };
        if let Some(kind) = obj.get("type").and_then(Value::as_str) {
            if matches!(kind, "image" | "audio" | "video" | "document") {
                return datafusion::common::exec_err!(
                    "question '{}' instructions contain a '{kind}' media block, but {provider_name} only allows text instructions",
                    bounded_label(key)
                );
            }
            if kind == "text" {
                validate_google_content_block(block, provider_name)?;
            }
        }
        Ok(())
    };
    match instructions {
        Value::Object(_) => check_block(instructions),
        Value::Array(items) if items.iter().any(looks_like_google_content_block) => {
            for item in items {
                if !looks_like_google_content_block(item) {
                    return datafusion::common::exec_err!(
                        "question '{}' instructions mix content blocks with non-block items",
                        bounded_label(key)
                    );
                }
                check_block(item)?;
            }
            Ok(())
        }
        _ => Ok(()),
    }
}

fn is_google_text_content_block(value: &Value) -> bool {
    let Some(obj) = value.as_object() else {
        return false;
    };
    obj.get("type").and_then(Value::as_str) == Some("text")
        && obj
            .get("text")
            .and_then(Value::as_str)
            .is_some_and(|s| !s.is_empty())
        && obj.keys().all(|k| matches!(k.as_str(), "type" | "text"))
}

fn is_google_text_content_or_array(value: &Value) -> bool {
    is_google_text_content_block(value)
        || value.as_array().is_some_and(|items| {
            !items.is_empty() && items.iter().all(is_google_text_content_block)
        })
}

fn value_as_google_string(value: &Value, max_nesting: usize, max_bytes: usize) -> Result<String> {
    match value {
        Value::String(text) => Ok(text.clone()),
        Value::Null => Ok(String::new()),
        other => canonical_json_string(other, max_nesting, max_bytes),
    }
}

fn encode_google_request(
    request: &DecisionRequest,
    max_nesting: usize,
    max_bytes: usize,
    multimodal_input: bool,
) -> Result<Value> {
    let input = match &request.input {
        Value::String(text) => Value::String(text.clone()),
        value if multimodal_input && is_validated_google_multimodal_input(value) => value.clone(),
        other => Value::String(canonical_json_string(other, max_nesting, max_bytes)?),
    };

    let mut questions = Map::new();
    for (key, question) in request.questions.iter().collect::<BTreeMap<_, _>>() {
        questions.insert(
            key.clone(),
            encode_google_question(question, max_nesting, max_bytes)?,
        );
    }

    let mut body = Map::new();
    body.insert("model".into(), Value::String(request.model.clone()));
    body.insert("input".into(), input);
    body.insert("questions".into(), Value::Object(questions));
    Ok(Value::Object(body))
}

fn encode_google_question(
    question: &DecisionQuestion,
    max_nesting: usize,
    max_bytes: usize,
) -> Result<Value> {
    let mut obj = Map::new();
    let effective_type = if question.r#type.is_noul_like() {
        "noul"
    } else {
        question.r#type.as_str()
    };
    obj.insert("type".into(), Value::String(effective_type.to_owned()));

    if let Some(instructions) = &question.instructions {
        let encoded = match instructions {
            Value::String(text) => Value::String(text.clone()),
            value if is_google_text_content_or_array(value) => value.clone(),
            other => Value::String(canonical_json_string(other, max_nesting, max_bytes)?),
        };
        obj.insert("instructions".into(), encoded);
    }

    if let Some(criteria) = &question.criteria {
        if question.r#type.is_noul_like() {
            if let Some(map) = criteria.as_object() {
                let mut translated = Map::new();
                if let Some(true_val) = map.get("true_description").or_else(|| map.get("true")) {
                    if !true_val.is_null() {
                        translated.insert(
                            "true_description".into(),
                            Value::String(value_as_google_string(
                                true_val,
                                max_nesting,
                                max_bytes,
                            )?),
                        );
                    }
                }
                if let Some(false_val) = map.get("false_description").or_else(|| map.get("false")) {
                    if !false_val.is_null() {
                        translated.insert(
                            "false_description".into(),
                            Value::String(value_as_google_string(
                                false_val,
                                max_nesting,
                                max_bytes,
                            )?),
                        );
                    }
                }
                if !translated.is_empty() {
                    obj.insert("criteria".into(), Value::Object(translated));
                }
            }
        } else if question.r#type == DecisionQuestionType::Choice {
            if let Some(map) = criteria.as_object() {
                let mut translated = Map::new();
                for (opt_key, opt_val) in map {
                    translated.insert(
                        opt_key.clone(),
                        Value::String(value_as_google_string(opt_val, max_nesting, max_bytes)?),
                    );
                }
                obj.insert("criteria".into(), Value::Object(translated));
            }
        } else if question.r#type == DecisionQuestionType::Score {
            if let Some(levels) = criteria.as_array() {
                let mut translated = Vec::with_capacity(levels.len());
                for level in levels {
                    translated.push(Value::String(value_as_google_string(
                        level,
                        max_nesting,
                        max_bytes,
                    )?));
                }
                obj.insert("criteria".into(), Value::Array(translated));
            }
        } else {
            obj.insert("criteria".into(), criteria.clone());
        }
    }

    for (extra_key, extra_val) in &question.extra {
        obj.insert(extra_key.clone(), extra_val.clone());
    }

    Ok(Value::Object(obj))
}

fn encode_system_one_request(
    request: &DecisionRequest,
    normalize_predicate_to_noul: bool,
) -> Result<Value> {
    let mut questions = Map::new();
    for (key, question) in request.questions.iter().collect::<BTreeMap<_, _>>() {
        let mut obj = Map::new();
        let effective_type = if normalize_predicate_to_noul && question.r#type.is_noul_like() {
            "noul"
        } else {
            question.r#type.as_str()
        };
        obj.insert("type".into(), Value::String(effective_type.to_owned()));
        if let Some(instructions) = &question.instructions {
            obj.insert("instructions".into(), instructions.clone());
        }
        if let Some(criteria) = &question.criteria {
            if question.r#type.is_noul_like() {
                if let Some(map) = criteria.as_object() {
                    let mut translated = Map::new();
                    if let Some(true_val) = map.get("true").or_else(|| map.get("true_description"))
                    {
                        translated.insert("true".into(), true_val.clone());
                    }
                    if let Some(false_val) =
                        map.get("false").or_else(|| map.get("false_description"))
                    {
                        translated.insert("false".into(), false_val.clone());
                    }
                    obj.insert("criteria".into(), Value::Object(translated));
                } else {
                    obj.insert("criteria".into(), criteria.clone());
                }
            } else {
                obj.insert("criteria".into(), criteria.clone());
            }
        }
        for (extra_key, extra_val) in &question.extra {
            obj.insert(extra_key.clone(), extra_val.clone());
        }
        questions.insert(key.clone(), Value::Object(obj));
    }

    let mut body = Map::new();
    body.insert("model".into(), Value::String(request.model.clone()));
    body.insert("state".into(), request.input.clone());
    body.insert("questions".into(), Value::Object(questions));
    Ok(Value::Object(body))
}

fn record_usage(raw: &str, requested_model: &str, metrics: &DecisionMetrics, pricing: Pricing) {
    use crate::json_value::{
        extract_object_field, parse_json_f64_slice, parse_json_str_slice, parse_json_u64_slice,
    };

    let Some(usage) = extract_object_field(raw, "usage") else {
        metrics.unpriced_requests.add(1);
        return;
    };
    let input = extract_object_field(usage, "input_tokens")
        .and_then(parse_json_u64_slice)
        .or_else(|| {
            extract_object_field(usage, "total_input_tokens").and_then(parse_json_u64_slice)
        })
        .or_else(|| extract_object_field(usage, "prompt_tokens").and_then(parse_json_u64_slice))
        .and_then(|value| usize::try_from(value).ok());
    let output = extract_object_field(usage, "output_tokens")
        .and_then(parse_json_u64_slice)
        .or_else(|| {
            extract_object_field(usage, "total_output_tokens").and_then(parse_json_u64_slice)
        })
        .or_else(|| extract_object_field(usage, "completion_tokens").and_then(parse_json_u64_slice))
        .and_then(|value| usize::try_from(value).ok())
        .unwrap_or(0);
    metrics.input_tokens.add(input.unwrap_or(0));
    metrics.output_tokens.add(output);
    match pricing {
        Pricing::ModelRates {
            rates,
            fallback_to_requested,
        } => {
            let model_owned = extract_object_field(raw, "model").and_then(parse_json_str_slice);
            let model = model_owned.as_deref().or(if fallback_to_requested {
                Some(requested_model)
            } else {
                None
            });
            let cost = model
                .and_then(|seen| rates.iter().find(|rate| rate.model == seen))
                .and_then(|rate| compute_nano_cost(input?, rate.pico_per_token));
            match cost {
                Some(cost) => metrics.estimated_cost_nano_usd.add(cost),
                None => metrics.unpriced_requests.add(1),
            }
        }
        Pricing::FlatRate { pico_per_token } => {
            match input.and_then(|tokens| compute_nano_cost(tokens, pico_per_token)) {
                Some(cost) => metrics.estimated_cost_nano_usd.add(cost),
                None => metrics.unpriced_requests.add(1),
            }
        }
        Pricing::ReportedCost => {
            let reported = extract_object_field(usage, "cost")
                .and_then(parse_json_f64_slice)
                .and_then(reported_cost_nano);
            match reported {
                Some(cost) => metrics.estimated_cost_nano_usd.add(cost),
                None => metrics.unpriced_requests.add(1),
            }
        }
    }
}

fn compute_nano_cost(tokens: usize, pico_per_token: u64) -> Option<usize> {
    let tokens = u128::try_from(tokens).ok()?;
    let pico = tokens.checked_mul(u128::from(pico_per_token))?;
    let nano = pico.checked_add(500)? / 1_000;
    usize::try_from(nano).ok()
}

fn reported_cost_nano(cost: f64) -> Option<usize> {
    if !cost.is_finite() || cost < 0.0 {
        return None;
    }
    let nano = (cost * 1_000_000_000.0).round();
    if !nano.is_finite() || !(0.0..18_446_744_073_709_551_616.0).contains(&nano) {
        return None;
    }
    usize::try_from(nano as u64).ok()
}

fn retry_after(value: &str) -> Option<Duration> {
    if let Ok(seconds) = value.trim().parse::<u64>() {
        return Some(Duration::from_secs(seconds));
    }
    httpdate::parse_http_date(value)
        .ok()
        .map(|date| date.duration_since(SystemTime::now()).unwrap_or_default())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn retry_after_supports_seconds_dates_and_malformed_headers() {
        assert_eq!(retry_after("3"), Some(Duration::from_secs(3)));
        assert_eq!(retry_after("invalid"), None);
        assert_eq!(retry_after("-1"), None);
        assert_eq!(
            retry_after("Sun, 06 Nov 1994 08:49:37 GMT"),
            Some(Duration::ZERO)
        );
        let future = httpdate::fmt_http_date(SystemTime::now() + Duration::from_secs(3));
        let wait = retry_after(&future).unwrap();
        assert!(wait > Duration::from_secs(1) && wait <= Duration::from_secs(3));
    }

    #[test]
    fn servers_choose_their_own_endpoint_wire_format_and_default_model() {
        let google = Google::new(None, Google::DEFAULT_BASE_URL).unwrap();
        assert_eq!(
            google.endpoint,
            "https://generativelanguage.googleapis.com/v1beta/decisions"
        );
        assert_eq!(google.default_model, "gemini-decision-2");
        assert_eq!(google.key_name, "GEMINI_API_KEY");
        assert_eq!(google.wire_format, WireFormat::Google);
        assert_eq!(google.auth, AuthScheme::Header("x-goog-api-key".into()));

        let typesafe = TypeSafe::new(None, "https://api.typesafe.ai/").unwrap();
        assert_eq!(typesafe.endpoint, "https://api.typesafe.ai/v1/systemone");
        assert_eq!(typesafe.default_model, "jev-1.16.0");
        assert_eq!(typesafe.key_name, "TYPESAFE_API_KEY");
        assert_eq!(typesafe.wire_format, WireFormat::SystemOne);
        assert_eq!(typesafe.auth, AuthScheme::Bearer);

        let openrouter = OpenRouter::new(None, "https://openrouter.ai").unwrap();
        assert_eq!(
            openrouter.endpoint,
            "https://openrouter.ai/api/v1/decisions"
        );
        assert_eq!(openrouter.default_model, "typesafe/jev-1.16");
        assert_eq!(openrouter.key_name, "OPENROUTER_API_KEY");
        assert_eq!(openrouter.wire_format, WireFormat::SystemOne);

        let compatible = Compatible::new(
            None,
            "https://ai-gateway.vercel.sh/typesafe/v1/systemone",
            "typesafe-ai/jev",
        )
        .unwrap();
        assert_eq!(
            compatible.endpoint,
            "https://ai-gateway.vercel.sh/typesafe/v1/systemone"
        );
        assert_eq!(compatible.default_model, "typesafe-ai/jev");
        assert_eq!(compatible.key_name, "DECISIONS_API_KEY");
    }

    #[test]
    fn builder_rejects_bad_urls_keys_and_reserved_headers() {
        assert!(Compatible::new(Some("k".into()), "not-a-url", "m").is_err());
        assert!(TypeSafe::new(Some("bad\nkey".into()), "https://api.typesafe.ai").is_err());
        assert!(Google::new(
            Some("k".into()),
            "https://generativelanguage.googleapis.com"
        )
        .unwrap()
        .with_header("Authorization", "Bearer nope")
        .is_err());
        assert!(Google::new(
            Some("k".into()),
            "https://generativelanguage.googleapis.com"
        )
        .unwrap()
        .with_header("x-goog-api-key", "nope")
        .is_err());
    }

    #[test]
    fn google_and_system_one_translate_noul_criteria_and_structured_input() {
        let request: DecisionRequest = serde_json::from_value(json!({
            "model": "gemini-decision-2",
            "input": {"b": 2, "a": 1},
            "questions": {
                "q0": {
                    "type": "noul",
                    "instructions": "Is a < b?",
                    "criteria": {"true": "yes", "false": "no"}
                }
            }
        }))
        .unwrap();

        let google = Google::new(Some("k".into()), "http://127.0.0.1:1").unwrap();
        let google_json: Value =
            serde_json::from_slice(&google.encode_wire_request(&request).unwrap()).unwrap();
        assert_eq!(google_json["input"], r#"{"a":1,"b":2}"#);
        assert_eq!(
            google_json["questions"]["q0"]["criteria"],
            json!({"true_description": "yes", "false_description": "no"})
        );

        let mut google_style = request.clone();
        google_style.questions.get_mut("q0").unwrap().criteria = Some(json!({
            "true_description": "yes",
            "false_description": "no"
        }));
        let typesafe = TypeSafe::new(Some("k".into()), "http://127.0.0.1:1").unwrap();
        let ts_json: Value =
            serde_json::from_slice(&typesafe.encode_wire_request(&google_style).unwrap()).unwrap();
        assert_eq!(ts_json["state"], json!({"a": 1, "b": 2}));
        assert_eq!(
            ts_json["questions"]["q0"]["criteria"],
            json!({"true": "yes", "false": "no"})
        );
    }

    #[test]
    fn google_multimodal_blocks_require_explicit_opt_in_and_strict_validation() {
        let media_request: DecisionRequest = serde_json::from_value(json!({
            "model": "gemini-decision-2",
            "input": [
                {"type": "text", "text": "Photo:"},
                {"type": "image", "uri": "https://example.test/a.jpg", "mime_type": "image/jpeg"}
            ],
            "questions": {
                "q0": {"type": "noul", "instructions": "Damaged?"}
            }
        }))
        .unwrap();

        // Safe by default: serialized as plain JSON string, NOT promoted to remote media fetch!
        let safe_google = Google::new(Some("k".into()), "http://127.0.0.1:1").unwrap();
        let safe_wire: Value =
            serde_json::from_slice(&safe_google.encode_wire_request(&media_request).unwrap())
                .unwrap();
        assert!(safe_wire["input"].is_string());

        // With explicit opt-in: valid multimodal blocks are preserved.
        let mm_google = Google::new(Some("k".into()), "http://127.0.0.1:1")
            .unwrap()
            .with_multimodal_input(true);
        let mm_wire: Value =
            serde_json::from_slice(&mm_google.encode_wire_request(&media_request).unwrap())
                .unwrap();
        assert!(mm_wire["input"].is_array());
        assert_eq!(mm_wire["input"][1]["type"], "image");

        // Malformed multimodal block (missing mime_type) is rejected instead of silently stringified.
        let bad_media: DecisionRequest = serde_json::from_value(json!({
            "model": "gemini-decision-2",
            "input": [
                {"type": "text", "text": "Photo:"},
                {"type": "image", "uri": "https://example.test/a.jpg"}
            ],
            "questions": {
                "q0": {"type": "noul", "instructions": "Damaged?"}
            }
        }))
        .unwrap();
        assert!(mm_google.encode_wire_request(&bad_media).is_err());
    }

    #[test]
    fn allowlisted_error_parser_never_echoes_arbitrary_server_text_or_user_input() {
        let (detail, _) = parse_allowlisted_error(422, Some(b"private text"), "KEY");
        assert!(!detail.unwrap().contains("private text"));

        let leak_400 = br#"{"error":{"code":"INVALID_ARGUMENT","message":"Bearer sk-secret-123 state=SSN 123-45-6789"}}"#;
        let (detail, code) = parse_allowlisted_error(400, Some(leak_400), "KEY");
        let detail = detail.unwrap();
        assert_eq!(code.as_deref(), Some("INVALID_ARGUMENT"));
        assert!(!detail.contains("sk-secret-123"), "{detail}");
        assert!(!detail.contains("123-45-6789"), "{detail}");

        let typesafe_422 = br#"{"detail":[{"loc":["body","questions","user_secret_key","criteria"],"msg":"SECRET MSG","type":"too_long","input":"SECRET USER DATA"}]}"#;
        let (detail, _) = parse_allowlisted_error(422, Some(typesafe_422), "KEY");
        let detail = detail.unwrap();
        assert!(
            detail.contains("body.questions.<key>.criteria (too_long)"),
            "{detail}"
        );
        assert!(!detail.contains("user_secret_key"), "{detail}");
        assert!(!detail.contains("SECRET MSG"), "{detail}");
        assert!(!detail.contains("SECRET USER DATA"), "{detail}");

        let typesafe_400 =
            br#"{"detail":{"code":"max_tokens_exceeded","message":"secret row text"}}"#;
        let (detail, code) = parse_allowlisted_error(400, Some(typesafe_400), "KEY");
        assert_eq!(code.as_deref(), Some("max_tokens_exceeded"));
        let detail = detail.unwrap();
        assert!(detail.contains("max_tokens_exceeded"));
        assert!(!detail.contains("secret row text"));

        // Arbitrary ASCII tokens in accepted_question_types and validation `type` must never echo.
        let leaky_tokens = br#"{"error":{"code":400,"metadata":{"accepted_question_types":["noul","SECRET_TOKEN_123"]}},"detail":[{"loc":["body","questions"],"type":"LEAKY_CUSTOM_TYPE"}]}"#;
        let (detail, _) = parse_allowlisted_error(400, Some(leaky_tokens), "KEY");
        let detail = detail.unwrap();
        assert!(detail.contains("noul"), "{detail}");
        assert!(!detail.contains("SECRET_TOKEN_123"), "{detail}");
        assert!(!detail.contains("LEAKY_CUSTOM_TYPE"), "{detail}");
        assert!(detail.contains("validation_error"), "{detail}");

        // OpenRouter 403 moderation payload classifies as recoverable `moderation` without leaking input.
        let or_mod = br#"{"error":{"code":403,"message":"Flagged","metadata":{"reasons":["violence"],"flagged_input":"SECRET USER INPUT"}}}"#;
        let (detail, code) = parse_allowlisted_error(403, Some(or_mod), "OPENROUTER_API_KEY");
        assert_eq!(code.as_deref(), Some("moderation"));
        let detail = detail.unwrap();
        assert!(detail.contains("moderation"), "{detail}");
        assert!(!detail.contains("SECRET USER INPUT"), "{detail}");
        assert!(!detail.contains("violence"), "{detail}");
    }

    #[test]
    fn round2_builder_and_payload_invariants() {
        // Concurrency above Semaphore::MAX_PERMITS returns Plan error instead of panicking.
        assert!(TypeSafe::new(Some("k".into()), "https://api.typesafe.ai")
            .unwrap()
            .with_max_concurrency(usize::MAX)
            .is_err());

        // Retry statuses below 400 are rejected so 2xx answers can never be re-billed.
        assert!(TypeSafe::new(Some("k".into()), "https://api.typesafe.ai")
            .unwrap()
            .with_retry_statuses(vec![200])
            .is_err());

        // Header/auth conflict is caught regardless of builder call order; framing headers rejected.
        assert!(
            Compatible::new(Some("k".into()), "https://example.test/decide/", "m")
                .unwrap()
                .with_header("x-my-key", "old")
                .unwrap()
                .with_auth(AuthScheme::Header("X-My-Key".into()))
                .is_err()
        );
        assert!(
            Compatible::new(Some("k".into()), "https://example.test/decide/", "m")
                .unwrap()
                .with_auth(AuthScheme::Header("content-type".into()))
                .is_err()
        );
        assert!(
            Compatible::new(Some("k".into()), "https://example.test/decide/", "m")
                .unwrap()
                .with_header("transfer-encoding", "chunked")
                .is_err()
        );

        // URL userinfo is rejected; Compatible preserves meaningful trailing slash.
        assert!(Compatible::new(
            Some("k".into()),
            "https://user:pass@example.test/decide",
            "m"
        )
        .is_err());
        let slash =
            Compatible::new(Some("k".into()), "https://example.test/api/decide/", "m").unwrap();
        assert_eq!(slash.endpoint, "https://example.test/api/decide/");

        // Custom max_nesting_depth = usize::MAX does not overflow on envelope slack.
        let mut huge_caps = ProviderCapabilities::compatible("Huge");
        huge_caps.max_nesting_depth = usize::MAX;
        let huge = Compatible::new(Some("k".into()), "https://example.test/decide", "m")
            .unwrap()
            .with_capabilities(huge_caps);
        let simple_req: DecisionRequest = serde_json::from_value(json!({
            "model": "m",
            "input": "hello",
            "questions": {"q0": {"type": "noul", "instructions": "Ok?"}}
        }))
        .unwrap();
        assert!(huge.encode_wire_request(&simple_req).is_ok());

        // Multimodal exclusivity checks field presence (rejects data + uri: null).
        let mm_google = Google::new(Some("k".into()), "http://127.0.0.1:1")
            .unwrap()
            .with_multimodal_input(true);
        let both_keys: DecisionRequest = serde_json::from_value(json!({
            "model": "gemini-decision-2",
            "input": [{"type": "image", "data": "AAAA", "uri": null, "mime_type": "image/png"}],
            "questions": {"q0": {"type": "noul", "instructions": "Ok?"}}
        }))
        .unwrap();
        assert!(mm_google.encode_wire_request(&both_keys).is_err());

        // Extension field depth is validated against max_nesting_depth.
        let mut deep_extra = json!("leaf");
        for _ in 0..70 {
            deep_extra = json!([deep_extra]);
        }
        let deep_req: DecisionRequest = serde_json::from_value(json!({
            "model": "liquid/d1.3",
            "input": "x",
            "questions": {"q0": {"type": "extract_number", "instructions": "N?", "schema": deep_extra}}
        }))
        .unwrap();
        let or = OpenRouter::new(Some("k".into()), "http://127.0.0.1:1").unwrap();
        assert!(or.encode_wire_request(&deep_req).is_err());

        // Top-level body fields are forwarded and reserved keys are rejected.
        assert!(or.clone().with_body_field("model", json!("x")).is_err());
        let with_provider = or
            .with_body_field("provider", json!({"order": ["TypeSafe"]}))
            .unwrap();
        let wire: Value =
            serde_json::from_slice(&with_provider.encode_wire_request(&simple_req).unwrap())
                .unwrap();
        assert_eq!(wire["provider"], json!({"order": ["TypeSafe"]}));

        // Unlisted 3xx/4xx/501 statuses are fatal by default.
        for status in [301, 308, 405, 406, 409, 410, 426, 501] {
            assert!(
                with_provider.fatal_status(status, None, false),
                "HTTP {status} must be fatal"
            );
        }
        assert!(!with_provider.fatal_status(403, Some("moderation"), false));

        // Round 3 invariants:
        // 1. Case-insensitive reserved body-field collision & whitespace rejection.
        assert!(with_provider
            .clone()
            .with_body_field("Model", json!("x"))
            .is_err());
        assert!(with_provider
            .clone()
            .with_body_field("INPUT", json!("x"))
            .is_err());
        assert!(with_provider
            .clone()
            .with_body_field("Questions", json!({}))
            .is_err());
        assert!(with_provider
            .clone()
            .with_body_field(" provider ", json!({}))
            .is_err());

        // 2. Base URLs with query/fragment components are rejected; endpoint fragments rejected.
        assert!(Google::new(Some("k".into()), "https://example.test?token=x").is_err());
        assert!(TypeSafe::new(Some("k".into()), "https://example.test#frag").is_err());
        assert!(OpenRouter::new(Some("k".into()), "https://example.test?a=1").is_err());
        assert!(Compatible::new(Some("k".into()), "https://example.test/api#frag", "m").is_err());
        assert!(Compatible::new(Some("k".into()), "https://example.test/api?v=1", "m").is_ok());

        // 3. OpenRouter accepted_question_types includes all documented types & reports filtered count.
        let or_types = br#"{"error":{"code":400,"metadata":{"accepted_question_types":["noul","multi_extract_text","extract_forecast","SECRET_FUTURE_TYPE"]}}}"#;
        let (detail, _) = parse_allowlisted_error(400, Some(or_types), "OPENROUTER_API_KEY");
        let detail = detail.unwrap();
        assert!(detail.contains("multi_extract_text"), "{detail}");
        assert!(detail.contains("extract_forecast"), "{detail}");
        assert!(detail.contains("and 1 other type(s)"), "{detail}");
        assert!(!detail.contains("SECRET_FUTURE_TYPE"), "{detail}");

        // 4. Predicate alias catches unknown field typos just like noul.
        let pred_typo: DecisionRequest = serde_json::from_value(json!({
            "model": "typesafe/jev-1.16",
            "input": "x",
            "questions": {"q0": {"type": "predicate", "instructions": "Q?", "critera": {}}}
        }))
        .unwrap();
        assert!(with_provider.encode_wire_request(&pred_typo).is_err());

        // 5. TypeSafe Direct `box` unlocks when jev-1.14.0+ has both image header and assets.
        let box_req: DecisionRequest = serde_json::from_value(json!({
            "model": "jev-1.16.0",
            "input": "img",
            "questions": {"b0": {"type": "box", "instructions": "Find"}}
        }))
        .unwrap();
        let ts_plain = TypeSafe::new(Some("k".into()), "http://127.0.0.1:1").unwrap();
        assert!(ts_plain.encode_wire_request(&box_req).is_err());
        let ts_box = ts_plain
            .with_header("TypeSafe-Danger-Zone-Images", "true")
            .unwrap()
            .with_body_field(
                "assets",
                json!({"img0": {"format": "png", "data_base64": "AA=="}}),
            )
            .unwrap();
        assert!(ts_box.encode_wire_request(&box_req).is_ok());
        let mut box_113 = box_req.clone();
        box_113.model = "jev-1.13.0".into();
        assert!(ts_box.encode_wire_request(&box_113).is_err());

        // Round 4 invariants:
        // 1. Custom retry statuses never downgrade mandatory fatal statuses (such as 401).
        let retry_401 = TypeSafe::new(Some("k".into()), "http://127.0.0.1:1")
            .unwrap()
            .with_retry_statuses(vec![401])
            .unwrap();
        assert!(retry_401.fatal_status(401, None, false));

        // 2. with_body_field validates finite numbers (rejects 1e400) and byte limits as Plan errors.
        let huge_num: Value = serde_json::from_str(r#"{"n": 1e400}"#).unwrap();
        assert!(matches!(
            TypeSafe::new(Some("k".into()), "http://127.0.0.1:1")
                .unwrap()
                .with_body_field("extra", huge_num),
            Err(DataFusionError::Plan(_))
        ));
        assert!(matches!(
            TypeSafe::new(Some("k".into()), "http://127.0.0.1:1")
                .unwrap()
                .with_body_field("extra", json!("x".repeat(500)))
                .unwrap()
                .with_max_request_bytes(100),
            Err(DataFusionError::Plan(_))
        ));
        // Aggregate extra body fields exceeding max_request_bytes fail as Plan errors.
        assert!(matches!(
            TypeSafe::new(Some("k".into()), "http://127.0.0.1:1")
                .unwrap()
                .with_body_field("a", json!("x".repeat(600_000)))
                .unwrap()
                .with_body_field("b", json!("y".repeat(600_000))),
            Err(DataFusionError::Plan(_))
        ));
    }
}
