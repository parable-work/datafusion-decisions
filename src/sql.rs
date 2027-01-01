use std::ops::ControlFlow;

use crate::contract::{DecisionArgumentName as Arg, DecisionQuestionType};
use datafusion::sql::{
    parser::{CopyToSource, ResetStatement, Statement as DFStatement},
    sqlparser::ast::{
        Expr, FunctionArg, FunctionArgExpr, FunctionArgOperator, FunctionArguments, Ident, Value,
        VisitMut, VisitorMut,
    },
};

pub fn parameter_names(name: &str) -> Option<Vec<&'static str>> {
    let arguments = if name == DecisionQuestionType::MULTI_FUNCTION {
        vec![Arg::Input, Arg::Questions, Arg::Model]
    } else if DecisionQuestionType::TYPED_FUNCTIONS.contains(&name) {
        vec![Arg::Input, Arg::Instructions, Arg::Criteria, Arg::Model]
    } else {
        return None;
    };
    Some(arguments.iter().map(Arg::as_str).collect())
}

/// If `statement` is `RESET decisions.<setting>`, return the setting key name
/// (such as `"model"` or `"on_error"`).
pub(crate) fn reset_decisions_target(statement: &DFStatement) -> Option<String> {
    let DFStatement::Reset(ResetStatement::Variable(name)) = statement else {
        return None;
    };
    let normalized = name
        .0
        .iter()
        .map(|part| part.to_string().trim_matches('"').to_ascii_lowercase())
        .collect::<Vec<_>>()
        .join(".");
    normalized.strip_prefix("decisions.").map(str::to_owned)
}

/// Fill omitted optional arguments directly on the parsed DataFusion AST
/// (without ever round-tripping SQL text back through `Display`).
///
/// DataFusion still resolves, validates, and reorders named arguments through
/// `Signature::with_parameter_names`.
pub(crate) fn normalize_statement(statement: &mut DFStatement) {
    let mut normalizer = Defaults;
    visit_df_statement(statement, &mut normalizer);
}

fn visit_df_statement(statement: &mut DFStatement, normalizer: &mut Defaults) {
    match statement {
        DFStatement::Statement(stmt) => {
            let _: ControlFlow<()> = stmt.visit(normalizer);
        }
        DFStatement::CopyTo(copy) => {
            if let CopyToSource::Query(query) = &mut copy.source {
                let _: ControlFlow<()> = query.visit(normalizer);
            }
        }
        DFStatement::Explain(explain) => {
            visit_df_statement(&mut explain.statement, normalizer);
        }
        DFStatement::CreateExternalTable(_)
        | DFStatement::CreateExternalCatalog(_)
        | DFStatement::Reset(_) => {}
    }
}

struct Defaults;

impl VisitorMut for Defaults {
    type Break = ();

    fn post_visit_expr(&mut self, expression: &mut Expr) -> ControlFlow<()> {
        let Expr::Function(function) = expression else {
            return ControlFlow::Continue(());
        };
        // Only the unqualified registered SQL surface belongs to this normalizer.
        if function.name.0.len() != 1 {
            return ControlFlow::Continue(());
        }
        let Some(identifier) = function.name.0[0].as_ident() else {
            return ControlFlow::Continue(());
        };
        let name = if identifier.quote_style.is_some() {
            identifier.value.clone()
        } else {
            identifier.value.to_ascii_lowercase()
        };
        let Some(names) = parameter_names(&name) else {
            return ControlFlow::Continue(());
        };
        let FunctionArguments::List(list) = &mut function.args else {
            return ControlFlow::Continue(());
        };
        if list.duplicate_treatment.is_some() || !list.clauses.is_empty() {
            return ControlFlow::Continue(());
        }
        let required = 2;
        if list.args.len() < required || list.args.len() >= names.len() {
            return ControlFlow::Continue(());
        }
        let mut positional = 0;
        let mut named = Vec::new();
        for argument in &list.args {
            match argument {
                FunctionArg::Unnamed(FunctionArgExpr::Expr(_)) => {
                    if !named.is_empty() {
                        return ControlFlow::Continue(());
                    }
                    positional += 1;
                }
                FunctionArg::Named { name, .. }
                | FunctionArg::ExprNamed {
                    name: Expr::Identifier(name),
                    ..
                } => {
                    let key = if name.quote_style.is_some() {
                        name.value.clone()
                    } else {
                        name.value.to_ascii_lowercase()
                    };
                    named.push(key);
                }
                _ => return ControlFlow::Continue(()),
            }
        }
        let missing: Vec<&str> = names
            .iter()
            .skip(positional)
            .copied()
            .filter(|name| !named.iter().any(|present| present == name))
            .collect();
        if missing.is_empty() || missing.iter().any(|name| !is_optional(name)) {
            return ControlFlow::Continue(());
        }
        for name in missing {
            list.args.push(if named.is_empty() {
                FunctionArg::Unnamed(FunctionArgExpr::Expr(Expr::Value(Value::Null.into())))
            } else {
                FunctionArg::Named {
                    name: Ident::new(name),
                    arg: FunctionArgExpr::Expr(Expr::Value(Value::Null.into())),
                    operator: FunctionArgOperator::RightArrow,
                }
            });
        }
        ControlFlow::Continue(())
    }
}

fn is_optional(name: &str) -> bool {
    matches!(name, "criteria" | "model")
}
