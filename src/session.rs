use std::any::Any;

use crate::contract::{DecisionOnError, DecisionsSessionOptions};
use datafusion::common::{
    config::{ConfigEntry, ConfigExtension, ConfigOptions, ExtensionOptions},
    Result,
};

/// DataFusion configuration adapter for `SET decisions.*`.
/// Deep cloning keeps SET changes out of already planned queries.
#[derive(Debug, Clone, Default)]
pub struct DecisionsConfig(pub DecisionsSessionOptions);

impl DecisionsConfig {
    /// Validate session options before inserting them into a DataFusion context.
    pub fn try_from_options(options: DecisionsSessionOptions) -> Result<Self> {
        validate_model(options.model.as_deref())?;
        Ok(Self(options))
    }

    pub(crate) fn options(config: &ConfigOptions) -> DecisionsSessionOptions {
        config
            .extensions
            .get::<Self>()
            .map(|extension| extension.0.clone())
            .unwrap_or_default()
    }
}

impl ConfigExtension for DecisionsConfig {
    const PREFIX: &'static str = "decisions";
}

impl ExtensionOptions for DecisionsConfig {
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }

    fn cloned(&self) -> Box<dyn ExtensionOptions> {
        Box::new(self.clone())
    }

    fn set(&mut self, key: &str, value: &str) -> Result<()> {
        match key {
            "on_error" => {
                self.0.on_error = match value {
                    "fail" => DecisionOnError::Fail,
                    "null" => DecisionOnError::Null,
                    _ => {
                        return datafusion::common::config_err!(
                            "decisions.on_error must be 'fail' or 'null', got '{value}'"
                        )
                    }
                };
            }
            "model" => {
                validate_model(Some(value)).map_err(|_| {
                    datafusion::common::config_datafusion_err!("decisions.model cannot be empty")
                })?;
                self.0.model = Some(value.to_owned());
            }
            _ => return datafusion::common::config_err!("unknown decisions setting: {key}"),
        }
        Ok(())
    }

    fn entries(&self) -> Vec<ConfigEntry> {
        vec![
            ConfigEntry {
                key: "decisions.on_error".into(),
                value: Some(self.0.on_error.to_string()),
                description: "fail aborts the query; null returns NULL for recoverable row errors",
            },
            ConfigEntry {
                key: "decisions.model".into(),
                value: self.0.model.clone(),
                description: "Optional session model override for decision calls that omit model",
            },
        ]
    }
}

pub(crate) fn reset_setting(
    context: &datafusion::prelude::SessionContext,
    key: &str,
) -> Result<()> {
    let state_ref = context.state_ref();
    let mut state = state_ref.write();
    let extensions = &mut state.config_mut().options_mut().extensions;
    if extensions.get::<DecisionsConfig>().is_none() {
        extensions.insert(DecisionsConfig::default());
    }
    let config = extensions
        .get_mut::<DecisionsConfig>()
        .expect("DecisionsConfig was just ensured");
    match key {
        "model" => config.0.model = None,
        "on_error" => config.0.on_error = DecisionOnError::Fail,
        _ => return datafusion::common::config_err!("unknown decisions setting: {key}"),
    }
    Ok(())
}

pub(crate) fn validate_model(model: Option<&str>) -> Result<()> {
    if model.is_some_and(|model| model.trim().is_empty()) {
        return datafusion::common::exec_err!("decision model cannot be empty");
    }
    Ok(())
}
