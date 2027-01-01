//! DataFusion SQL functions for calibrated decision models.
//!
//! `noul`, `choice`, `score`, and `decisions` expose Google-aligned decision
//! signatures over Apache DataFusion, translating seamlessly across
//! [`Google`] (Gemini Decisions API), [`TypeSafe`] (Jev System One API),
//! [`OpenRouter`] (Decisions API), and [`Compatible`] endpoints.

mod arrow_json;
mod contract;
mod execution;
mod joins;
mod json_value;
mod metrics;
mod planner;
mod provider;
mod reuse;
mod session;
mod sql;
mod state;
mod udf;

pub use contract::{
    ChoiceResult, DecisionArgumentName, DecisionOnError, DecisionQuestion, DecisionQuestionType,
    DecisionRequest, DecisionsSessionOptions, ScoreResult,
};
pub use metrics::DecisionMetrics;
pub use provider::{
    AuthScheme, Compatible, DecisionHttpError, DecisionProvider, Google, OpenRouter,
    ProviderCapabilities, TypeSafe, WireFormat,
};
pub use session::DecisionsConfig;
pub use sql::parameter_names;
pub use udf::{register_decisions, DecisionUdf};

pub use register_decisions as register;

/// Parse, fill omitted optional decision arguments directly in the AST (preserving
/// the session SQL dialect, parser options, and exact literal quoting), validate
/// session-aware planning rules, and return a DataFusion [`datafusion::dataframe::DataFrame`].
///
/// Also supports `RESET decisions.model` and `RESET decisions.on_error`.
pub async fn sql(
    context: &datafusion::prelude::SessionContext,
    query: &str,
) -> datafusion::common::Result<datafusion::dataframe::DataFrame> {
    let state = context.state();
    let mut statement =
        state.sql_to_statement(query, &state.config().options().sql_parser.dialect)?;
    if let Some(key) = sql::reset_decisions_target(&statement) {
        session::reset_setting(context, &key)?;
        return context
            .execute_logical_plan(datafusion::logical_expr::LogicalPlan::EmptyRelation(
                datafusion::logical_expr::EmptyRelation {
                    produce_one_row: false,
                    schema: std::sync::Arc::new(datafusion::common::DFSchema::empty()),
                },
            ))
            .await;
    }
    sql::normalize_statement(&mut statement);
    let plan = state.statement_to_plan(statement).await?;
    udf::validate_plan_for_session(&plan, &state)?;
    context.execute_logical_plan(plan).await
}
