use std::{
    collections::{BTreeMap, HashMap, HashSet},
    hash::{Hash, Hasher},
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc, Mutex,
    },
};

use arrow::datatypes::{DataType, Field, FieldRef, Fields};
use async_trait::async_trait;
use datafusion::{
    common::{
        config::ConfigOptions,
        tree_node::{TreeNode, TreeNodeRecursion},
        DataFusionError, Result, ScalarValue,
    },
    execution::session_state::SessionStateBuilder,
    logical_expr::{
        async_udf::{AsyncScalarUDF, AsyncScalarUDFImpl},
        ColumnarValue, Expr, LogicalPlan, ReturnFieldArgs, ScalarFunctionArgs, ScalarUDF,
        ScalarUDFImpl, Signature, Volatility,
    },
    optimizer::AnalyzerRule,
    prelude::SessionContext,
};
use futures::StreamExt;
use serde_json::{Map, Value};

use crate::{
    arrow_json::{ChoiceColumnBuilder, F64ColumnBuilder, ScoreColumnBuilder, Utf8ColumnBuilder},
    contract::{
        ChoiceResult, DecisionOnError, DecisionQuestion, DecisionQuestionType, DecisionRequest,
        DecisionsSessionOptions, ScoreResult,
    },
    execution::{batch_cache, fingerprint, BatchCache, DecisionsPhysicalOptimizer},
    metrics::{current_metrics, DecisionMetrics},
    parameter_names,
    provider::{
        allowlisted_question_type, bounded_label, validate_question_extra_fields, DecisionProvider,
    },
    session::{validate_model, DecisionsConfig},
    state::{
        canonical_json_string, is_supported_input_field, is_utf8_or_null_type,
        parse_json_value_with_limits, state_json_with_limits, structured_text_with_limits,
        ENVELOPE_NESTING_SLACK, HARD_MAX_NESTING,
    },
};

const PROBABILITY_EPSILON: f64 = 1e-6;

#[derive(Debug, Clone)]
pub struct DecisionUdf {
    name: &'static str,
    signature: Signature,
    provider: Arc<DecisionProvider>,
    output: DataType,
}

impl PartialEq for DecisionUdf {
    fn eq(&self, other: &Self) -> bool {
        self.name == other.name && Arc::ptr_eq(&self.provider, &other.provider)
    }
}
impl Eq for DecisionUdf {}
impl Hash for DecisionUdf {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.name.hash(state);
        Arc::as_ptr(&self.provider).hash(state);
    }
}

impl DecisionUdf {
    pub fn new(name: &'static str, provider: Arc<DecisionProvider>) -> Result<Self> {
        let names = parameter_names(name)
            .ok_or_else(|| DataFusionError::Plan(format!("unknown decision function '{name}'")))?;
        let signature =
            Signature::any(names.len(), Volatility::Stable).with_parameter_names(names)?;
        let output = match name {
            "noul" => DataType::Float64,
            "decisions" => DataType::Utf8,
            "choice" => choice_type(),
            "score" => score_type(),
            _ => return datafusion::common::plan_err!("unknown decision function '{name}'"),
        };
        Ok(Self {
            name,
            signature,
            provider,
            output,
        })
    }
}

fn probability_map() -> DataType {
    DataType::Map(
        Arc::new(Field::new(
            "entries",
            DataType::Struct(Fields::from(vec![
                Field::new("key", DataType::Utf8, false),
                Field::new("value", DataType::Float64, true),
            ])),
            false,
        )),
        false,
    )
}

fn legend_map() -> DataType {
    DataType::Map(
        Arc::new(Field::new(
            "entries",
            DataType::Struct(Fields::from(vec![
                Field::new("key", DataType::Utf8, false),
                Field::new("value", DataType::Utf8, true),
            ])),
            false,
        )),
        false,
    )
}

fn choice_type() -> DataType {
    DataType::Struct(Fields::from(vec![
        Field::new("choice", DataType::Utf8, true),
        Field::new("confidence", DataType::Float64, true),
        Field::new("probabilities", probability_map(), true),
    ]))
}

fn score_type() -> DataType {
    DataType::Struct(Fields::from(vec![
        Field::new("score", DataType::Float64, true),
        Field::new("confidence", DataType::Float64, true),
        Field::new("probabilities", probability_map(), true),
        Field::new("legend", legend_map(), true),
    ]))
}

impl ScalarUDFImpl for DecisionUdf {
    fn name(&self) -> &str {
        self.name
    }
    fn signature(&self) -> &Signature {
        &self.signature
    }
    fn return_type(&self, _: &[DataType]) -> Result<DataType> {
        Ok(self.output.clone())
    }
    fn return_field_from_args(&self, args: ReturnFieldArgs) -> Result<FieldRef> {
        if !self.provider.is_configured() {
            return datafusion::common::plan_err!(
                "{}",
                self.provider.missing_key_message(self.name)
            );
        }
        let expected = self.signature.parameter_names.as_ref().map_or(0, Vec::len);
        if args.arg_fields.len() != expected {
            return datafusion::common::plan_err!(
                "{} expects {expected} arguments after optional defaults are filled",
                self.name
            );
        }
        if let Some(input_field) = args.arg_fields.first() {
            if !is_supported_input_field(input_field) {
                return datafusion::common::plan_err!(
                    "{} input type {:?} cannot be represented losslessly as a decision input; pass UTF-8 text, Struct, Map, List, Parquet Variant, JSON Union, or NULL",
                    self.name,
                    input_field.data_type()
                );
            }
        }
        for (index, field) in args.arg_fields.iter().enumerate().skip(1) {
            if !is_utf8_or_null_type(field.data_type()) {
                return datafusion::common::plan_err!(
                    "{} argument {} must be UTF-8 text or NULL",
                    self.name,
                    index + 1
                );
            }
        }

        // `ReturnFieldArgs` does not carry session `ConfigOptions` (`SET decisions.model`).
        // Perform model-independent structural validation here, and only apply
        // model-specific limits here when an explicit non-NULL literal model was supplied.
        // Omitted models are validated against `SET decisions.model` by `DecisionsPlanningValidator`.
        let explicit_literal_model =
            match args.scalar_arguments.get(expected - 1).copied().flatten() {
                Some(value) => {
                    let model = optional_text(value.clone(), "model")
                        .map_err(|error| DataFusionError::Plan(error.to_string()))?;
                    validate_model(model.as_deref())
                        .map_err(|error| DataFusionError::Plan(error.to_string()))?;
                    model
                }
                None => None,
            };

        let parse_nesting = explicit_literal_model
            .as_deref()
            .map(|m| self.provider.max_nesting_for_model(m))
            .unwrap_or(HARD_MAX_NESTING);
        let max_bytes = self.provider.max_request_bytes();
        let preserve_utf8 = self.provider.preserve_plain_utf8_input();

        for (index, value) in args.scalar_arguments.iter().enumerate() {
            let Some(value) = value else {
                continue;
            };
            let result = match index {
                0 if !value.is_null() => state_json_with_limits(
                    (*value).clone(),
                    args.arg_fields.first().map(AsRef::as_ref),
                    parse_nesting,
                    max_bytes,
                    preserve_utf8,
                )
                .and_then(|input| {
                    if let Some(model) = explicit_literal_model.as_deref() {
                        self.provider.validate_input_value(&input, model)
                    } else {
                        Ok(())
                    }
                }),
                1 => required_text(
                    (*value).clone(),
                    if self.name == DecisionQuestionType::MULTI_FUNCTION {
                        "questions"
                    } else {
                        "instructions"
                    },
                )
                .and_then(|text| {
                    if let Some(model) = explicit_literal_model.as_deref() {
                        if self.name != DecisionQuestionType::MULTI_FUNCTION
                            && self
                                .provider
                                .capabilities_for_model(model)
                                .require_instructions
                            && text.is_empty()
                        {
                            return datafusion::common::exec_err!(
                                "{} instructions cannot be empty for {}",
                                self.name,
                                self.provider.capabilities_for_model(model).provider_name
                            );
                        }
                    }
                    Ok(())
                }),
                _ => Ok(()),
            };
            result.map_err(|error| DataFusionError::Plan(error.to_string()))?;
        }

        let validated = if self.name == DecisionQuestionType::MULTI_FUNCTION {
            args.scalar_arguments
                .get(1)
                .copied()
                .flatten()
                .map(|value| {
                    let text = required_text(value.clone(), "questions")?;
                    let questions = parse_questions(
                        &text,
                        parse_nesting.saturating_add(ENVELOPE_NESTING_SLACK),
                        max_bytes,
                    )?;
                    if let Some(model) = explicit_literal_model.as_deref() {
                        self.provider
                            .validate_questions_for_model(&questions, model)
                    } else {
                        validate_structural_questions(&questions)
                    }
                })
        } else {
            args.scalar_arguments
                .get(2)
                .copied()
                .flatten()
                .map(|value| {
                    let criteria = parse_criteria(
                        optional_text(value.clone(), "criteria")?,
                        parse_nesting,
                        max_bytes,
                    )?;
                    let kind = DecisionQuestionType::from_name(self.name)
                        .ok_or_else(|| DataFusionError::Internal("invalid decision type".into()))?;
                    if let Some(model) = explicit_literal_model.as_deref() {
                        self.provider.validate_criteria_for_model(
                            &kind,
                            criteria.as_ref(),
                            model,
                            None,
                        )
                    } else {
                        validate_structural_criteria(&kind, criteria.as_ref())
                    }
                })
        };
        if let Some(result) = validated {
            result.map_err(|error| DataFusionError::Plan(error.to_string()))?;
        }
        Ok(Arc::new(Field::new(self.name, self.output.clone(), true)))
    }
    fn invoke_with_args(&self, _: ScalarFunctionArgs) -> Result<ColumnarValue> {
        datafusion::common::not_impl_err!("{} requires asynchronous execution", self.name)
    }
}

/// Session-aware planning validator (`AnalyzerRule`) that sees `SET decisions.model`
/// in `ConfigOptions` and validates literal arguments against the effective model
/// at planning time before any HTTP request is issued.
#[derive(Debug)]
struct DecisionsPlanningValidator {
    provider: Arc<DecisionProvider>,
    functions: Vec<Arc<ScalarUDF>>,
}

impl AnalyzerRule for DecisionsPlanningValidator {
    fn name(&self) -> &str {
        "decisions_planning_validator"
    }

    fn analyze(&self, plan: LogicalPlan, config: &ConfigOptions) -> Result<LogicalPlan> {
        let session_model = DecisionsConfig::options(config).model;
        let default_model = session_model
            .as_deref()
            .unwrap_or(self.provider.default_model());
        let max_bytes = self.provider.max_request_bytes();
        let preserve_utf8 = self.provider.preserve_plain_utf8_input();
        self.validate_plan(&plan, default_model, max_bytes, preserve_utf8)?;
        Ok(plan)
    }
}

pub(crate) fn validate_plan_for_session(
    plan: &LogicalPlan,
    state: &datafusion::execution::SessionState,
) -> Result<()> {
    for rule in &state.analyzer().rules {
        if rule.name() == "decisions_planning_validator" {
            rule.analyze(plan.clone(), state.config().options())?;
        }
    }
    Ok(())
}

impl DecisionsPlanningValidator {
    fn validate_plan(
        &self,
        plan: &LogicalPlan,
        default_model: &str,
        max_bytes: usize,
        preserve_utf8: bool,
    ) -> Result<()> {
        plan.apply(|node| {
            let in_values = matches!(node, LogicalPlan::Values(_));
            let mut validation_error = None;
            node.apply_expressions(|expr| {
                expr.apply(|sub| {
                    match sub {
                        Expr::ScalarFunction(call)
                            if self
                                .functions
                                .iter()
                                .any(|function| function.as_ref() == call.func.as_ref()) =>
                        {
                            if in_values {
                                validation_error = Some(DataFusionError::Plan(format!(
                                    "decision function '{}' cannot be evaluated directly inside VALUES; compute it in a SELECT query instead",
                                    call.func.name()
                                )));
                                return Ok(TreeNodeRecursion::Stop);
                            }
                            if let Err(err) = self.validate_call(
                                call.func.name(),
                                &call.args,
                                default_model,
                                max_bytes,
                                preserve_utf8,
                            ) {
                                validation_error = Some(err);
                                return Ok(TreeNodeRecursion::Stop);
                            }
                        }
                        Expr::ScalarSubquery(subquery) => {
                            if let Err(err) = self.validate_plan(
                                &subquery.subquery,
                                default_model,
                                max_bytes,
                                preserve_utf8,
                            ) {
                                validation_error = Some(err);
                                return Ok(TreeNodeRecursion::Stop);
                            }
                        }
                        Expr::Exists(exists) => {
                            if let Err(err) = self.validate_plan(
                                &exists.subquery.subquery,
                                default_model,
                                max_bytes,
                                preserve_utf8,
                            ) {
                                validation_error = Some(err);
                                return Ok(TreeNodeRecursion::Stop);
                            }
                        }
                        Expr::InSubquery(in_subquery) => {
                            if let Err(err) = self.validate_plan(
                                &in_subquery.subquery.subquery,
                                default_model,
                                max_bytes,
                                preserve_utf8,
                            ) {
                                validation_error = Some(err);
                                return Ok(TreeNodeRecursion::Stop);
                            }
                        }
                        Expr::SetComparison(set_comparison) => {
                            if let Err(err) = self.validate_plan(
                                &set_comparison.subquery.subquery,
                                default_model,
                                max_bytes,
                                preserve_utf8,
                            ) {
                                validation_error = Some(err);
                                return Ok(TreeNodeRecursion::Stop);
                            }
                        }
                        _ => {}
                    }
                    Ok(TreeNodeRecursion::Continue)
                })?;
                if validation_error.is_some() {
                    Ok(TreeNodeRecursion::Stop)
                } else {
                    Ok(TreeNodeRecursion::Continue)
                }
            })?;
            if let Some(err) = validation_error {
                return Err(DataFusionError::Plan(err.to_string()));
            }
            Ok(TreeNodeRecursion::Continue)
        })?;
        Ok(())
    }
    fn validate_call(
        &self,
        name: &str,
        args: &[Expr],
        session_default_model: &str,
        max_bytes: usize,
        preserve_utf8: bool,
    ) -> Result<()> {
        let Some(model_expr) = args.last() else {
            return Ok(());
        };
        // Only apply model-specific limits when the model is statically known
        // (literal string OR literal NULL resolved against session/provider default).
        let effective_model = match literal_scalar_and_field(model_expr) {
            Some((scalar, _)) => {
                let explicit = optional_text(scalar.clone(), "model")?;
                validate_model(explicit.as_deref())?;
                explicit.unwrap_or_else(|| session_default_model.to_owned())
            }
            None => return Ok(()),
        };

        let max_nesting = self.provider.max_nesting_for_model(&effective_model);

        if let Some((input_scalar, input_field)) = args.first().and_then(literal_scalar_and_field) {
            if !input_scalar.is_null() {
                let input = state_json_with_limits(
                    input_scalar.clone(),
                    input_field.as_ref(),
                    max_nesting,
                    max_bytes,
                    preserve_utf8,
                )?;
                self.provider
                    .validate_input_value(&input, &effective_model)?;
            }
        }

        if name == DecisionQuestionType::MULTI_FUNCTION {
            if let Some((q_scalar, _)) = args.get(1).and_then(literal_scalar_and_field) {
                let text = required_text(q_scalar.clone(), "questions")?;
                let questions = parse_questions(
                    &text,
                    max_nesting.saturating_add(ENVELOPE_NESTING_SLACK),
                    max_bytes,
                )?;
                self.provider
                    .validate_questions_for_model(&questions, &effective_model)?;
            }
        } else {
            if let Some((inst_scalar, _)) = args.get(1).and_then(literal_scalar_and_field) {
                let text = required_text(inst_scalar.clone(), "instructions")?;
                if self
                    .provider
                    .capabilities_for_model(&effective_model)
                    .require_instructions
                    && text.is_empty()
                {
                    return datafusion::common::exec_err!(
                        "{name} instructions cannot be empty for {}",
                        self.provider
                            .capabilities_for_model(&effective_model)
                            .provider_name
                    );
                }
            }
            if let Some((crit_scalar, _)) = args.get(2).and_then(literal_scalar_and_field) {
                let criteria = parse_criteria(
                    optional_text(crit_scalar.clone(), "criteria")?,
                    max_nesting,
                    max_bytes,
                )?;
                let kind = DecisionQuestionType::from_name(name)
                    .ok_or_else(|| DataFusionError::Internal("invalid decision type".into()))?;
                self.provider.validate_criteria_for_model(
                    &kind,
                    criteria.as_ref(),
                    &effective_model,
                    None,
                )?;
            }
        }
        Ok(())
    }
}

fn literal_scalar_and_field(expr: &Expr) -> Option<(&ScalarValue, Option<Field>)> {
    match expr {
        Expr::Literal(scalar, metadata) => {
            let field = metadata.as_ref().map(|meta| {
                Field::new("literal", scalar.data_type(), true).with_metadata(meta.to_hashmap())
            });
            Some((scalar, field))
        }
        Expr::Cast(cast) => {
            literal_scalar_and_field(&cast.expr).filter(|(scalar, _)| scalar.is_null())
        }
        _ => None,
    }
}

enum RowOutput {
    Null,
    Float(f64),
    RawJson(Arc<str>),
    Choice(ChoiceResult),
    Score(ScoreResult),
}

struct TransientReservation {
    cache: Arc<Mutex<BatchCache>>,
    reserved: usize,
}

impl TransientReservation {
    fn new(cache: Arc<Mutex<BatchCache>>) -> Self {
        Self { cache, reserved: 0 }
    }

    fn grow(&mut self, bytes: usize) -> Result<()> {
        if bytes == 0 {
            return Ok(());
        }
        self.cache
            .lock()
            .map_err(cache_error)?
            .reserve_transient(bytes)?;
        self.reserved = self.reserved.saturating_add(bytes);
        Ok(())
    }
}

impl Drop for TransientReservation {
    fn drop(&mut self) {
        if self.reserved > 0 {
            if let Ok(mut guard) = self.cache.lock() {
                guard.release_transient(self.reserved);
            }
        }
    }
}

enum CriteriaValidation {
    ChoiceKeys(HashSet<String>),
    ScoreLevels(usize),
}

impl CriteriaValidation {
    fn from_criteria(function: &str, criteria: Option<Value>) -> Option<Self> {
        match (function, criteria) {
            ("choice", Some(Value::Object(map))) => {
                Some(Self::ChoiceKeys(map.into_iter().map(|(k, _)| k).collect()))
            }
            ("score", Some(Value::Array(levels))) => Some(Self::ScoreLevels(levels.len())),
            _ => None,
        }
    }

    fn estimated_bytes(&self) -> usize {
        match self {
            Self::ChoiceKeys(keys) => keys
                .iter()
                .map(|k| k.len().saturating_add(std::mem::size_of::<String>()))
                .sum::<usize>()
                .saturating_add(64),
            Self::ScoreLevels(_) => std::mem::size_of::<usize>(),
        }
    }
}

struct PreparedPayload {
    model: String,
    validation: Option<Arc<CriteriaValidation>>,
    wire_bytes: Vec<u8>,
    key: [u8; 32],
}

enum PreparedRow {
    Null,
    Error(DataFusionError),
    Duplicate {
        key: [u8; 32],
        validation: Option<Arc<CriteriaValidation>>,
    },
    Request {
        model: String,
        validation: Option<Arc<CriteriaValidation>>,
        wire_bytes: Vec<u8>,
        key: [u8; 32],
    },
}

enum WindowOutcome {
    Output(RowOutput),
    ReadyRaw {
        raw: Arc<str>,
        validation: Option<Arc<CriteriaValidation>>,
    },
    LookupCache {
        key: [u8; 32],
        validation: Option<Arc<CriteriaValidation>>,
    },
    Aborted,
}

enum OutputBuilder {
    Utf8(Utf8ColumnBuilder),
    F64(F64ColumnBuilder),
    Choice(Box<ChoiceColumnBuilder>),
    Score(Box<ScoreColumnBuilder>),
}

impl OutputBuilder {
    fn fixed_batch_bytes(name: &str, capacity: usize) -> usize {
        match name {
            DecisionQuestionType::MULTI_FUNCTION => Utf8ColumnBuilder::fixed_batch_bytes(capacity),
            "noul" => F64ColumnBuilder::fixed_batch_bytes(capacity),
            "choice" => ChoiceColumnBuilder::fixed_batch_bytes(capacity),
            _ => ScoreColumnBuilder::fixed_batch_bytes(capacity),
        }
    }

    fn new(name: &str, capacity: usize) -> Self {
        match name {
            DecisionQuestionType::MULTI_FUNCTION => Self::Utf8(Utf8ColumnBuilder::new(capacity)),
            "noul" => Self::F64(F64ColumnBuilder::new(capacity)),
            "choice" => Self::Choice(Box::new(ChoiceColumnBuilder::new(capacity))),
            _ => Self::Score(Box::new(ScoreColumnBuilder::new(capacity))),
        }
    }

    fn append_output(
        &mut self,
        output: RowOutput,
        transient: &mut TransientReservation,
    ) -> Result<()> {
        match (self, output) {
            (Self::Utf8(builder), RowOutput::RawJson(text)) => {
                let bytes = builder
                    .check_and_add_bytes(text.len())
                    .map_err(DataFusionError::ResourcesExhausted)?;
                transient.grow(bytes)?;
                builder.append_value(&text);
                Ok(())
            }
            (Self::Utf8(builder), RowOutput::Null) => {
                builder.append_null();
                Ok(())
            }
            (Self::F64(builder), RowOutput::Float(value)) => builder
                .append_value(value)
                .map_err(DataFusionError::Execution),
            (Self::F64(builder), RowOutput::Null) => {
                builder.append_null();
                Ok(())
            }
            (Self::Choice(builder), RowOutput::Choice(value)) => {
                let bytes = builder
                    .check_and_account(&value)
                    .map_err(DataFusionError::ResourcesExhausted)?;
                transient.grow(bytes)?;
                builder
                    .append_value(&value)
                    .map_err(DataFusionError::Execution)
            }
            (Self::Choice(builder), RowOutput::Null) => {
                builder.append_null().map_err(DataFusionError::Execution)
            }
            (Self::Score(builder), RowOutput::Score(value)) => {
                let bytes = builder
                    .check_and_account(&value)
                    .map_err(DataFusionError::ResourcesExhausted)?;
                transient.grow(bytes)?;
                builder
                    .append_value(&value)
                    .map_err(DataFusionError::Execution)
            }
            (Self::Score(builder), RowOutput::Null) => {
                builder.append_null().map_err(DataFusionError::Execution)
            }
            _ => datafusion::common::internal_err!("unexpected row output variant"),
        }
    }

    fn append_null(&mut self, transient: &mut TransientReservation) -> Result<()> {
        self.append_output(RowOutput::Null, transient)
    }

    fn finish(self) -> Result<arrow::array::ArrayRef> {
        match self {
            Self::Utf8(builder) => Ok(builder.finish()),
            Self::F64(builder) => Ok(builder.finish()),
            Self::Choice(builder) => builder.finish().map_err(DataFusionError::Execution),
            Self::Score(builder) => builder.finish().map_err(DataFusionError::Execution),
        }
    }
}

#[async_trait]
impl AsyncScalarUDFImpl for DecisionUdf {
    async fn invoke_async_with_args(&self, args: ScalarFunctionArgs) -> Result<ColumnarValue> {
        let expected = self.signature.parameter_names.as_ref().map_or(0, Vec::len);
        if args.args.len() != expected {
            return datafusion::common::exec_err!(
                "{} expects {expected} arguments after optional defaults are filled",
                self.name
            );
        }
        let settings = DecisionsConfig::options(&args.config_options);
        let default_model = settings
            .model
            .as_deref()
            .unwrap_or(self.provider.default_model());
        let metrics = current_metrics();
        let cache = batch_cache()?;
        let demand_driven = cache.lock().map_err(cache_error)?.is_demand_driven();
        let window_size = if demand_driven {
            1
        } else {
            self.provider.batch_concurrency()
        };
        let window_byte_cap = self.provider.max_request_bytes().max(1_048_576);
        let mut transient = TransientReservation::new(cache.clone());
        // Reserve fixed per-batch output builder buffers BEFORE constructing builders.
        transient.grow(OutputBuilder::fixed_batch_bytes(
            self.name,
            args.number_rows,
        ))?;
        let mut builder = OutputBuilder::new(self.name, args.number_rows);

        let mut start = 0;
        while start < args.number_rows {
            let max_end = (start + window_size).min(args.number_rows);
            let mut window_reservation = TransientReservation::new(cache.clone());
            let mut prepared = Vec::with_capacity(max_end - start);
            let mut seen_in_window: HashMap<[u8; 32], Option<Arc<CriteriaValidation>>> =
                HashMap::new();
            let mut distinct_new_keys: usize = 0;
            let mut window_wire_bytes: usize = 0;
            let mut consumed = start;

            for row in start..max_end {
                if !prepared.is_empty() && window_wire_bytes >= window_byte_cap {
                    break;
                }
                consumed = row + 1;
                match self.prepare_row(&args, row, default_model) {
                    Ok(Some(payload)) => {
                        if let Some(shared_validation) = seen_in_window.get(&payload.key) {
                            prepared.push(PreparedRow::Duplicate {
                                key: payload.key,
                                validation: shared_validation.clone(),
                            });
                        } else {
                            let already_cached = cache
                                .lock()
                                .map_err(cache_error)?
                                .get(&payload.key)
                                .is_some();
                            let validation_bytes = payload
                                .validation
                                .as_deref()
                                .map_or(0, CriteriaValidation::estimated_bytes);
                            if already_cached {
                                if validation_bytes > 0 {
                                    window_reservation.grow(validation_bytes)?;
                                    window_wire_bytes =
                                        window_wire_bytes.saturating_add(validation_bytes);
                                }
                                seen_in_window.insert(payload.key, payload.validation.clone());
                                prepared.push(PreparedRow::Duplicate {
                                    key: payload.key,
                                    validation: payload.validation,
                                });
                            } else {
                                let bytes = payload
                                    .wire_bytes
                                    .len()
                                    .saturating_add(payload.model.len())
                                    .saturating_add(validation_bytes)
                                    .saturating_add(64);
                                window_reservation.grow(bytes)?;
                                window_wire_bytes = window_wire_bytes.saturating_add(bytes);
                                distinct_new_keys += 1;
                                seen_in_window.insert(payload.key, payload.validation.clone());
                                prepared.push(PreparedRow::Request {
                                    model: payload.model,
                                    validation: payload.validation,
                                    wire_bytes: payload.wire_bytes,
                                    key: payload.key,
                                });
                            }
                        }
                    }
                    Ok(None) => prepared.push(PreparedRow::Null),
                    Err(error) => {
                        let stop = settings.on_error != DecisionOnError::Null || is_fatal(&error);
                        if stop {
                            // Fail fast before dispatching a concurrent window when a local
                            // error already dooms the query; serial windows (window_size == 1)
                            // already have no prior unsent rows in `prepared`.
                            metrics.failures.add(1);
                            return Err(error);
                        }
                        prepared.push(PreparedRow::Error(error));
                    }
                }
            }

            if distinct_new_keys > 0 {
                cache
                    .lock()
                    .map_err(cache_error)?
                    .prepare_additional(distinct_new_keys)?;
            }

            let aborted = Arc::new(AtomicBool::new(false));
            let root = Arc::new(Mutex::new(None::<DataFusionError>));
            let root_ready = Arc::new(tokio::sync::Notify::new());
            let fail_fast = settings.on_error != DecisionOnError::Null;
            let defer_decode = window_size > 1;
            let mut stream = futures::stream::iter(prepared)
                .map(|item| {
                    let metrics = metrics.clone();
                    let cache = cache.clone();
                    let aborted = aborted.clone();
                    let root = root.clone();
                    let root_ready = root_ready.clone();
                    async move {
                        match self
                            .resolve_prepared(
                                item,
                                &metrics,
                                &cache,
                                &aborted,
                                fail_fast,
                                defer_decode,
                            )
                            .await
                        {
                            Err(error) if fail_fast || is_fatal(&error) => {
                                if let Ok(mut slot) = root.lock() {
                                    slot.get_or_insert(error);
                                }
                                aborted.store(true, Ordering::Release);
                                root_ready.notify_one();
                                futures::future::pending().await
                            }
                            other => other,
                        }
                    }
                })
                .buffered(window_size);

            let notified = root_ready.notified();
            tokio::pin!(notified);
            loop {
                let result = match futures::future::select(notified.as_mut(), stream.next()).await {
                    futures::future::Either::Left(((), _)) => {
                        let error = root.lock().map_err(cache_error)?.take().unwrap_or_else(|| {
                            DataFusionError::Internal(
                                "decision batch aborted without recorded error".into(),
                            )
                        });
                        metrics.failures.add(1);
                        return Err(error);
                    }
                    futures::future::Either::Right((Some(result), _)) => result,
                    futures::future::Either::Right((None, _)) => break,
                };
                let row_result = match result {
                    Ok(WindowOutcome::Output(output)) => Ok(output),
                    Ok(WindowOutcome::ReadyRaw { raw, validation }) => {
                        self.response_value(raw, validation.as_deref())
                    }
                    Ok(WindowOutcome::LookupCache { key, validation }) => {
                        let cached = cache.lock().map_err(cache_error)?.get(&key);
                        metrics.cache_hits.add(1);
                        match cached {
                            Some(Some(raw)) => self.response_value(raw, validation.as_deref()),
                            Some(None) => {
                                datafusion::common::exec_err!("cached decision request failed")
                            }
                            None => datafusion::common::internal_err!(
                                "missing cached decision response for duplicate row"
                            ),
                        }
                    }
                    Ok(WindowOutcome::Aborted) => {
                        let existing = root.lock().map_err(cache_error)?.take();
                        let error = match existing {
                            Some(error) => error,
                            None => {
                                notified.as_mut().await;
                                root.lock().map_err(cache_error)?.take().unwrap_or_else(|| {
                                    DataFusionError::Internal(
                                        "decision batch aborted without recorded error".into(),
                                    )
                                })
                            }
                        };
                        metrics.failures.add(1);
                        return Err(error);
                    }
                    Err(error) => Err(error),
                };
                match row_result {
                    Ok(output) => builder.append_output(output, &mut transient)?,
                    Err(error) => {
                        metrics.failures.add(1);
                        if settings.on_error != DecisionOnError::Null || is_fatal(&error) {
                            aborted.store(true, Ordering::Release);
                            return Err(error);
                        }
                        builder.append_null(&mut transient)?;
                    }
                }
            }
            drop(window_reservation);
            start = consumed;
        }

        let array = builder.finish()?;
        let actual = array.get_array_memory_size();
        if actual > transient.reserved {
            transient.grow(actual - transient.reserved)?;
        }
        drop(transient);
        Ok(ColumnarValue::Array(array))
    }
}

impl DecisionUdf {
    /// Validate each row before fingerprinting or spending. SQL NULL input is
    /// a successful NULL result, while invalid input/arguments are row errors.
    fn row_request(
        &self,
        values: &[ColumnarValue],
        input_field: Option<&Field>,
        row: usize,
        default_model: &str,
    ) -> Result<Option<DecisionRequest>> {
        let input = value_at(&values[0], row)?;
        if input.is_null() {
            return Ok(None);
        }
        let model = optional_text(value_at(&values[values.len() - 1], row)?, "model")?
            .unwrap_or_else(|| default_model.to_owned());
        validate_model(Some(&model))?;
        let max_nesting = self.provider.max_nesting_for_model(&model);
        let max_bytes = self.provider.max_request_bytes();
        let preserve_utf8 = self.provider.preserve_plain_utf8_input();
        let input =
            state_json_with_limits(input, input_field, max_nesting, max_bytes, preserve_utf8)?;
        let questions = if self.name == DecisionQuestionType::MULTI_FUNCTION {
            let text = required_text(value_at(&values[1], row)?, "questions")?;
            parse_questions(
                &text,
                max_nesting.saturating_add(ENVELOPE_NESTING_SLACK),
                max_bytes,
            )?
        } else {
            let raw_instructions = required_text(value_at(&values[1], row)?, "instructions")?;
            let instructions = if preserve_utf8 {
                Value::String(raw_instructions)
            } else {
                structured_text_with_limits(raw_instructions, max_nesting, max_bytes)
            };
            let criteria = parse_criteria(
                optional_text(value_at(&values[2], row)?, "criteria")?,
                max_nesting,
                max_bytes,
            )?;
            let kind = DecisionQuestionType::from_name(self.name)
                .ok_or_else(|| DataFusionError::Internal("invalid decision type".into()))?;
            let question = DecisionQuestion {
                r#type: kind,
                instructions: Some(instructions),
                criteria,
                extra: BTreeMap::new(),
            };
            HashMap::from([("q0".into(), question)])
        };
        Ok(Some(DecisionRequest {
            input,
            questions,
            model,
        }))
    }

    fn prepare_row(
        &self,
        args: &ScalarFunctionArgs,
        row: usize,
        default_model: &str,
    ) -> Result<Option<PreparedPayload>> {
        let Some(mut request) = self.row_request(
            &args.args,
            args.arg_fields.first().map(AsRef::as_ref),
            row,
            default_model,
        )?
        else {
            return Ok(None);
        };
        let wire_bytes = self.provider.encode_wire_request(&request)?;
        let key = fingerprint(&wire_bytes, args.config_options.clone())?;
        let validation = CriteriaValidation::from_criteria(
            self.name,
            request.questions.remove("q0").and_then(|q| q.criteria),
        )
        .map(Arc::new);
        Ok(Some(PreparedPayload {
            model: request.model,
            validation,
            wire_bytes,
            key,
        }))
    }

    async fn resolve_prepared(
        &self,
        item: PreparedRow,
        metrics: &DecisionMetrics,
        cache: &Arc<Mutex<BatchCache>>,
        aborted: &Arc<AtomicBool>,
        fail_fast: bool,
        defer_decode: bool,
    ) -> Result<WindowOutcome> {
        let (model, validation, wire_bytes, key) = match item {
            PreparedRow::Null => return Ok(WindowOutcome::Output(RowOutput::Null)),
            PreparedRow::Error(err) => return Err(err),
            PreparedRow::Duplicate { key, validation } => {
                // Resolved strictly in-order in the consumer loop after the
                // matching `Request` has finished and populated `BatchCache`.
                return Ok(WindowOutcome::LookupCache { key, validation });
            }
            PreparedRow::Request {
                model,
                validation,
                wire_bytes,
                key,
            } => (model, validation, wire_bytes, key),
        };
        if aborted.load(Ordering::Acquire) {
            return Ok(WindowOutcome::Aborted);
        }
        cache.lock().map_err(cache_error)?.prepare()?;
        let raw = match self
            .provider
            .send_encoded(wire_bytes, &model, self.name, metrics, Some(aborted))
            .await
        {
            Ok(crate::provider::SendOutcome::Aborted) => return Ok(WindowOutcome::Aborted),
            Ok(crate::provider::SendOutcome::Response(raw)) => {
                match cache.lock().map_err(cache_error)?.insert(key, Some(raw)) {
                    Ok(Some(raw)) => raw,
                    Ok(None) => {
                        return datafusion::common::internal_err!(
                            "missing decision response after insertion"
                        )
                    }
                    Err(err) => return Err(err),
                }
            }
            Err(error) => {
                if !fail_fast && !is_fatal(&error) {
                    cache.lock().map_err(cache_error)?.insert(key, None)?;
                }
                return Err(error);
            }
        };
        // Validate the response immediately so refusals, safety blocks, or
        // malformed answers trigger fast-abort before later queued rows spend.
        // In concurrent windows (`defer_decode`), drop decoded Choice/Score
        // structs before returning so large legends or probability maps do not
        // accumulate behind slow earlier rows; serial windows avoid the second decode.
        match self.response_value(Arc::clone(&raw), validation.as_deref())? {
            RowOutput::Choice(_) | RowOutput::Score(_) if defer_decode => {
                Ok(WindowOutcome::ReadyRaw { raw, validation })
            }
            output => Ok(WindowOutcome::Output(output)),
        }
    }

    fn response_value(
        &self,
        raw: Arc<str>,
        validation: Option<&CriteriaValidation>,
    ) -> Result<RowOutput> {
        use crate::json_value::{
            extract_all_object_fields, extract_top_level_nested_str, is_valid_json,
            parse_json_f64_slice, parse_json_str_slice, parse_json_u64_slice, parse_value,
        };

        if self.name == DecisionQuestionType::MULTI_FUNCTION {
            // Inspect top-level `prompt_feedback.block_reason` iteratively without
            // recursing into arbitrary extension fields (>127 levels), while still
            // preserving arbitrary/non-JSON/future payloads unchanged.
            if let Some(reason) =
                extract_top_level_nested_str(&raw, "prompt_feedback", "block_reason")
            {
                check_prompt_feedback_reason(&reason, self.provider.provider_name(), self.name)?;
            }
            return Ok(RowOutput::RawJson(raw));
        }

        // Validate full JSON grammar non-recursively so deeply nested sibling
        // extensions (>127 levels) never discard a valid, paid answer.
        if !is_valid_json(&raw) {
            return datafusion::common::exec_err!("invalid decision JSON value");
        }
        if let Some(reason) = extract_top_level_nested_str(&raw, "prompt_feedback", "block_reason")
        {
            check_prompt_feedback_reason(&reason, self.provider.provider_name(), self.name)?;
        }

        let answers_fields = extract_all_object_fields(&raw, "answers", false);
        if answers_fields.len() > 1 {
            return datafusion::common::exec_err!(
                "{} response for {} contains duplicate answers fields",
                self.provider.provider_name(),
                self.name
            );
        }
        let q0_fields = answers_fields
            .into_iter()
            .next()
            .map(|answers_field| extract_all_object_fields(answers_field.as_str(), "q0", false))
            .unwrap_or_default();
        if q0_fields.len() > 1 {
            return datafusion::common::exec_err!(
                "{} response for {} contains duplicate answers.q0 entries",
                self.provider.provider_name(),
                self.name
            );
        }
        let answer_opt = q0_fields.into_iter().next().map(|f| f.as_str());
        if answer_opt.is_none_or(|a| !a.trim_start().starts_with('{')) {
            // Some providers (such as OpenRouter) can emit an HTTP 200 payload
            // carrying an `error` object alongside absent, null, empty, or
            // non-object `answers.q0`.
            let error_objects: Vec<_> = extract_all_object_fields(&raw, "error", false)
                .into_iter()
                .filter(|f| f.as_str().trim_start().starts_with('{'))
                .collect();
            if !error_objects.is_empty() {
                let numeric_codes: Vec<u16> = error_objects
                    .iter()
                    .flat_map(|err_obj| extract_all_object_fields(err_obj.as_str(), "code", false))
                    .filter_map(|c| {
                        parse_json_u64_slice(c.as_str())
                            .and_then(|n| u16::try_from(n).ok())
                            .filter(|s| (400..=599).contains(s))
                    })
                    .collect();
                return Err(self.provider.classify_embedded_error(
                    &numeric_codes,
                    raw.as_bytes(),
                    self.name,
                ));
            }
        }
        let Some(answer) = answer_opt else {
            return datafusion::common::exec_err!(
                "{} response for {} is missing answers.q0",
                self.provider.provider_name(),
                self.name
            );
        };

        // Check ALL `type` fields in `answers.q0` so a duplicate, non-string, or
        // surrogate-corrupted `type` field can never bypass refusal/type checks.
        let type_fields = extract_all_object_fields(answer, "type", false);
        for tf in &type_fields {
            let Some(kind) = parse_json_str_slice(tf.as_str()) else {
                return datafusion::common::exec_err!(
                    "{} returned unexpected answer type '<unknown>' for {} (expected '{}')",
                    self.provider.provider_name(),
                    self.name,
                    self.name
                );
            };
            if kind == "refusal" {
                return datafusion::common::exec_err!(
                    "{} refused question 'q0' for {}",
                    self.provider.provider_name(),
                    self.name
                );
            }
            if kind != self.name {
                let safe_kind = allowlisted_question_type(&kind).unwrap_or("<unknown>");
                return datafusion::common::exec_err!(
                    "{} returned unexpected answer type '{}' for {} (expected '{}')",
                    self.provider.provider_name(),
                    safe_kind,
                    self.name,
                    self.name
                );
            }
        }
        if type_fields.len() > 1 {
            return datafusion::common::exec_err!(
                "{} response for {} contains duplicate answer type fields",
                self.provider.provider_name(),
                self.name
            );
        }

        let unique_field = |field_name: &str| -> Result<Option<&str>> {
            let values = extract_all_object_fields(answer, field_name, false);
            if values.len() > 1 {
                return datafusion::common::exec_err!(
                    "{} response for {} contains duplicate '{}' fields",
                    self.provider.provider_name(),
                    self.name,
                    field_name
                );
            }
            Ok(values.into_iter().next().map(|f| f.as_str()))
        };

        match self.name {
            "noul" => {
                let probability = unique_field("noul")?
                    .and_then(parse_json_f64_slice)
                    .ok_or_else(|| {
                        DataFusionError::Execution(format!(
                            "{} noul answer must contain a numeric probability from 0 to 1",
                            self.provider.provider_name()
                        ))
                    })?;
                let probability = validate_probability(probability, "noul answer")?;
                if let Some(conf_slice) = unique_field("confidence")? {
                    if conf_slice.trim() != "null" {
                        let confidence = parse_json_f64_slice(conf_slice).ok_or_else(|| {
                            DataFusionError::Execution(
                                "invalid decision noul response field confidence".into(),
                            )
                        })?;
                        validate_probability(confidence, "noul confidence")?;
                    }
                }
                Ok(RowOutput::Float(probability))
            }
            "choice" => {
                if !answer.trim_start().starts_with('{') {
                    return datafusion::common::exec_err!("invalid decision choice answer");
                }
                let mut obj = Map::with_capacity(3);
                for field in ["choice", "confidence", "probabilities"] {
                    if let Some(slice) = unique_field(field)? {
                        obj.insert(field.into(), parse_value(slice).map_err(json_error)?);
                    }
                }
                let mut typed: ChoiceResult = decode_response(self.name, Value::Object(obj))?;
                validate_optional_probabilities(
                    self.name,
                    &mut typed.confidence,
                    typed.probabilities.as_mut(),
                )?;
                if let Some(CriteriaValidation::ChoiceKeys(options)) = validation {
                    if !options.contains(&typed.choice) {
                        return datafusion::common::exec_err!(
                            "{} returned a choice that is not in the submitted criteria",
                            self.provider.provider_name()
                        );
                    }
                    if let Some(probabilities) = &typed.probabilities {
                        for key in probabilities.keys() {
                            if !options.contains(key) {
                                return datafusion::common::exec_err!(
                                    "{} choice probabilities contain a key not in the submitted criteria",
                                    self.provider.provider_name()
                                );
                            }
                        }
                    }
                }
                Ok(RowOutput::Choice(typed))
            }
            _ => {
                if !answer.trim_start().starts_with('{') {
                    return datafusion::common::exec_err!("invalid decision score answer");
                }
                let mut obj = Map::with_capacity(4);
                for field in ["score", "confidence", "probabilities", "legend"] {
                    if let Some(slice) = unique_field(field)? {
                        obj.insert(field.into(), parse_value(slice).map_err(json_error)?);
                    }
                }
                if let Some(Value::Object(legend)) = obj.get("legend").cloned() {
                    let mut stringified = Map::with_capacity(legend.len());
                    for (key, value) in legend {
                        let text = match value {
                            Value::String(s) => s,
                            Value::Null => String::new(),
                            other => canonical_json_string(
                                &other,
                                self.provider.capabilities().max_nesting_depth,
                                self.provider.max_response_bytes(),
                            )?,
                        };
                        stringified.insert(key, Value::String(text));
                    }
                    obj.insert("legend".into(), Value::Object(stringified));
                }
                let mut typed: ScoreResult = decode_response(self.name, Value::Object(obj))?;
                if !typed.score.is_finite() {
                    return datafusion::common::exec_err!(
                        "decision score answer must be a finite number"
                    );
                }
                validate_optional_probabilities(
                    self.name,
                    &mut typed.confidence,
                    typed.probabilities.as_mut(),
                )?;
                if let Some(&CriteriaValidation::ScoreLevels(level_count)) = validation {
                    let max_score = (level_count.saturating_sub(1)) as f64;
                    let tolerance = PROBABILITY_EPSILON * max_score.max(1.0);
                    if typed.score < -tolerance || typed.score > max_score + tolerance {
                        return datafusion::common::exec_err!(
                            "{} returned score {} outside the submitted rubric range 0..={}",
                            self.provider.provider_name(),
                            typed.score,
                            level_count.saturating_sub(1)
                        );
                    }
                    typed.score = typed.score.clamp(0.0, max_score);
                    if let Some(probabilities) = &typed.probabilities {
                        for key in probabilities.keys() {
                            if !is_valid_level_index(key, level_count) {
                                return datafusion::common::exec_err!(
                                    "{} score probabilities contain an index outside 0..{}",
                                    self.provider.provider_name(),
                                    level_count
                                );
                            }
                        }
                    }
                    if let Some(legend) = &typed.legend {
                        for key in legend.keys() {
                            if !is_valid_level_index(key, level_count) {
                                return datafusion::common::exec_err!(
                                    "{} score legend contains an index outside 0..{}",
                                    self.provider.provider_name(),
                                    level_count
                                );
                            }
                        }
                    }
                }
                Ok(RowOutput::Score(typed))
            }
        }
    }
}

fn check_prompt_feedback_reason(reason: &str, provider_name: &str, function: &str) -> Result<()> {
    let safe_reason = match reason {
        "safety" | "prohibited_content" | "blocklist" | "image_safety" | "recitation"
        | "language" | "spii" | "other" => reason,
        _ => "policy_block",
    };
    datafusion::common::exec_err!(
        "{provider_name} blocked {function} input (reason: {safe_reason})"
    )
}

fn is_valid_level_index(key: &str, level_count: usize) -> bool {
    key.parse::<usize>()
        .ok()
        .is_some_and(|index| index < level_count && index.to_string() == key)
}

/// Decode through the typed result struct, reporting only its top-level field.
/// Provider values and user-supplied probability keys must not enter errors.
fn decode_response<T: serde::de::DeserializeOwned>(function: &str, value: Value) -> Result<T> {
    serde_path_to_error::deserialize(value).map_err(|error| {
        let field = error
            .path()
            .iter()
            .next()
            .map(ToString::to_string)
            .unwrap_or_else(|| "result".into());
        DataFusionError::Execution(format!(
            "invalid decision {function} response field {field}"
        ))
    })
}

fn validate_probability(value: f64, field: &str) -> Result<f64> {
    if value.is_finite() && (-PROBABILITY_EPSILON..=1.0 + PROBABILITY_EPSILON).contains(&value) {
        return Ok(value.clamp(0.0, 1.0));
    }
    datafusion::common::exec_err!("decision {field} is outside 0.0..=1.0")
}

fn validate_optional_probabilities(
    function: &str,
    confidence: &mut Option<f64>,
    probabilities: Option<&mut HashMap<String, f64>>,
) -> Result<()> {
    if let Some(value) = confidence.as_mut() {
        *value = validate_probability(*value, &format!("{function} confidence"))?;
    }
    if let Some(probabilities) = probabilities {
        for probability in probabilities.values_mut() {
            *probability =
                validate_probability(*probability, &format!("{function} probabilities"))?;
        }
    }
    Ok(())
}

fn validate_structural_criteria(
    kind: &DecisionQuestionType,
    criteria: Option<&Value>,
) -> Result<()> {
    if kind.is_noul_like() {
        return crate::provider::validate_noul_criteria(criteria, kind.as_str());
    }
    match (kind, criteria) {
        (DecisionQuestionType::Choice, Some(Value::Object(_))) => Ok(()),
        (DecisionQuestionType::Score, Some(Value::Array(items))) => {
            if let Some(idx) = items.iter().position(Value::is_null) {
                return datafusion::common::exec_err!("score criteria level {idx} cannot be null");
            }
            Ok(())
        }
        (DecisionQuestionType::Choice, _) => datafusion::common::exec_err!(
            "choice criteria must be a JSON object mapping option keys to descriptions"
        ),
        (DecisionQuestionType::Score, _) => datafusion::common::exec_err!(
            "score criteria must be a JSON array of ordered level descriptions"
        ),
        _ => Ok(()),
    }
}

fn validate_structural_questions(questions: &HashMap<String, DecisionQuestion>) -> Result<()> {
    let mut keys: Vec<&String> = questions.keys().collect();
    keys.sort();
    for key in keys {
        let question = &questions[key];
        if key.is_empty() {
            return datafusion::common::exec_err!("decision question key cannot be empty");
        }
        validate_question_extra_fields(key, question)?;
        validate_structural_criteria(&question.r#type, question.criteria.as_ref())?;
    }
    Ok(())
}

// Do not expand a scalar rubric into one copy per row: large literal
// criteria remain one scalar and only the current request owns a copy.
fn value_at(value: &ColumnarValue, row: usize) -> Result<ScalarValue> {
    match value {
        ColumnarValue::Scalar(value) => Ok(value.clone()),
        ColumnarValue::Array(array) => ScalarValue::try_from_array(array, row),
    }
}

fn cache_error<T>(_: std::sync::PoisonError<T>) -> DataFusionError {
    DataFusionError::Internal("decisions batch cache unavailable".into())
}

fn is_fatal(error: &DataFusionError) -> bool {
    crate::provider::is_fatal_error(error)
}

fn json_error(_: serde_json::Error) -> DataFusionError {
    DataFusionError::Execution("invalid decision JSON value".into())
}

fn parse_criteria(
    text: Option<String>,
    max_nesting: usize,
    max_bytes: usize,
) -> Result<Option<Value>> {
    text.map(|text| {
        parse_json_value_with_limits(&text, max_nesting, max_bytes).map_err(|error| {
            DataFusionError::Execution(format!("invalid decision criteria JSON: {error}"))
        })
    })
    .transpose()
}

fn parse_questions(
    text: &str,
    max_nesting: usize,
    max_bytes: usize,
) -> Result<HashMap<String, DecisionQuestion>> {
    let value = parse_json_value_with_limits(text, max_nesting, max_bytes).map_err(|error| {
        DataFusionError::Execution(format!("decisions questions must be valid JSON: {error}"))
    })?;
    let Some(map) = value.as_object() else {
        return datafusion::common::exec_err!(
            "decisions questions must be a JSON object mapping question keys to question objects"
        );
    };
    if map.is_empty() {
        return datafusion::common::exec_err!("decisions questions cannot be empty");
    }
    let mut questions = HashMap::with_capacity(map.len());
    for (key, entry) in map {
        let question: DecisionQuestion = serde_json::from_value(entry.clone()).map_err(|_| {
            DataFusionError::Execution(format!(
                "decisions question '{}' must be a JSON object with a non-empty string 'type' field",
                bounded_label(key)
            ))
        })?;
        questions.insert(key.clone(), question);
    }
    Ok(questions)
}

fn optional_text(value: ScalarValue, name: &str) -> Result<Option<String>> {
    match value {
        ScalarValue::Dictionary(_, inner) => optional_text(*inner, name),
        ScalarValue::Utf8(value) | ScalarValue::LargeUtf8(value) | ScalarValue::Utf8View(value) => {
            Ok(value)
        }
        value if value.is_null() => Ok(None),
        _ => datafusion::common::exec_err!("decision {name} must be UTF-8 text"),
    }
}

fn required_text(value: ScalarValue, name: &str) -> Result<String> {
    optional_text(value, name)?
        .ok_or_else(|| DataFusionError::Execution(format!("decision {name} cannot be NULL")))
}

pub fn register_decisions(context: &SessionContext, provider: Arc<DecisionProvider>) -> Result<()> {
    let names: Vec<_> = DecisionQuestionType::TYPED_FUNCTIONS
        .into_iter()
        .chain(std::iter::once(DecisionQuestionType::MULTI_FUNCTION))
        .collect();
    // Validate the complete registration before changing the session.
    for name in &names {
        if context.state().scalar_functions().contains_key(*name) {
            return datafusion::common::plan_err!(
                "datafusion-decisions cannot replace already registered function '{name}'"
            );
        }
    }
    let functions = names
        .into_iter()
        .map(|name| {
            Ok(Arc::new(
                AsyncScalarUDF::new(Arc::new(DecisionUdf::new(name, provider.clone())?))
                    .into_scalar_udf(),
            ))
        })
        .collect::<Result<Vec<_>>>()?;
    let state_ref = context.state_ref();
    let mut state = state_ref.write();
    *state = SessionStateBuilder::new_from_existing(state.clone())
        .with_analyzer_rule(Arc::new(DecisionsPlanningValidator {
            provider: provider.clone(),
            functions: functions.clone(),
        }))
        .with_optimizer_rule(Arc::new(crate::joins::DecisionsInnerJoinFilters {
            functions: functions.clone(),
        }))
        .with_physical_optimizer_rule(Arc::new(DecisionsPhysicalOptimizer {
            functions: functions.clone(),
        }))
        .build();
    if state
        .config()
        .options()
        .extensions
        .get::<DecisionsConfig>()
        .is_none()
    {
        state
            .config_mut()
            .options_mut()
            .extensions
            .insert(DecisionsConfig::try_from_options(
                DecisionsSessionOptions {
                    model: None,
                    on_error: DecisionOnError::Fail,
                },
            )?);
    }
    drop(state);
    for function in functions {
        context.register_udf(function.as_ref().clone());
    }
    Ok(())
}
