//! Request and result types for calibrated decision models.
//!
//! The SQL functions speak this canonical shape. Each [`crate::DecisionProvider`]
//! translates it onto its server's HTTP wire format (Google Gemini Decisions,
//! TypeSafe System One, OpenRouter Decisions, or any compatible endpoint).
//! Model ids are opaque strings.

use std::{
    collections::{BTreeMap, HashMap},
    fmt,
};

use serde::{Deserialize, Deserializer, Serialize, Serializer};
use serde_json::Value;

use crate::json_value;

pub const GOOGLE_DEFAULT_MODEL: &str = "gemini-decision-2";
pub const TYPESAFE_DEFAULT_MODEL: &str = "jev-1.16.0";
pub const OPENROUTER_DEFAULT_MODEL: &str = "typesafe/jev-1.16";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum DecisionArgumentName {
    Input,
    Instructions,
    Criteria,
    Questions,
    Model,
}

impl DecisionArgumentName {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Input => "input",
            Self::Instructions => "instructions",
            Self::Criteria => "criteria",
            Self::Questions => "questions",
            Self::Model => "model",
        }
    }
}

/// Question primitive type.
///
/// The three core calibrated primitives (`noul`, `choice`, `score`) are shared
/// across Google Gemini Decisions, TypeSafe Jev, and OpenRouter. [`Self::Other`]
/// preserves provider-specific and future primitives (such as `multi_choice`,
/// `predicate`, or `extract_*`) inside `decisions(...)`.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum DecisionQuestionType {
    Noul,
    Choice,
    Score,
    Other(String),
}

impl DecisionQuestionType {
    pub const TYPED_FUNCTIONS: [&'static str; 3] = ["noul", "choice", "score"];
    pub const MULTI_FUNCTION: &'static str = "decisions";

    pub fn from_name(name: &str) -> Option<Self> {
        if name.trim().is_empty() {
            return None;
        }
        Some(match name {
            "noul" => Self::Noul,
            "choice" => Self::Choice,
            "score" => Self::Score,
            other => Self::Other(other.to_owned()),
        })
    }

    pub fn as_str(&self) -> &str {
        match self {
            Self::Noul => "noul",
            Self::Choice => "choice",
            Self::Score => "score",
            Self::Other(other) => other.as_str(),
        }
    }

    pub fn is_noul_like(&self) -> bool {
        matches!(self, Self::Noul) || matches!(self, Self::Other(name) if name == "predicate")
    }
}

impl fmt::Display for DecisionQuestionType {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

impl Serialize for DecisionQuestionType {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(self.as_str())
    }
}

impl<'de> Deserialize<'de> for DecisionQuestionType {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let name = String::deserialize(deserializer)?;
        Self::from_name(&name)
            .ok_or_else(|| serde::de::Error::custom("decision question type cannot be empty"))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum DecisionOnError {
    #[default]
    Fail,
    Null,
}

impl fmt::Display for DecisionOnError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            Self::Fail => "fail",
            Self::Null => "null",
        })
    }
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct DecisionQuestion {
    #[serde(rename = "type")]
    pub r#type: DecisionQuestionType,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub instructions: Option<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub criteria: Option<Value>,
    /// Additional provider- or model-specific fields on non-core question types
    /// (forwarded on [`DecisionQuestionType::Other`] and rejected on `noul`,
    /// `choice`, and `score` to catch typos before paying for a request).
    #[serde(default, flatten)]
    pub extra: BTreeMap<String, Value>,
}

impl<'de> Deserialize<'de> for DecisionQuestion {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct QuestionVisitor;

        impl<'de> serde::de::Visitor<'de> for QuestionVisitor {
            type Value = DecisionQuestion;

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("a decision question JSON object")
            }

            fn visit_map<M: serde::de::MapAccess<'de>>(
                self,
                mut map: M,
            ) -> Result<Self::Value, M::Error> {
                let mut kind: Option<DecisionQuestionType> = None;
                let mut seen_instructions = false;
                let mut instructions: Option<Value> = None;
                let mut seen_criteria = false;
                let mut criteria: Option<Value> = None;
                let mut extra = BTreeMap::new();

                while let Some(key) = map.next_key::<String>()? {
                    match key.as_str() {
                        "type" => {
                            if kind.is_some() {
                                return Err(serde::de::Error::duplicate_field("type"));
                            }
                            kind = Some(map.next_value()?);
                        }
                        "instructions" => {
                            if seen_instructions {
                                return Err(serde::de::Error::duplicate_field("instructions"));
                            }
                            seen_instructions = true;
                            instructions = map
                                .next_value::<Option<json_value::JsonValue>>()?
                                .map(|v| v.0);
                        }
                        "criteria" => {
                            if seen_criteria {
                                return Err(serde::de::Error::duplicate_field("criteria"));
                            }
                            seen_criteria = true;
                            criteria = map
                                .next_value::<Option<json_value::JsonValue>>()?
                                .map(|v| v.0);
                        }
                        _ => {
                            if extra.contains_key(&key) {
                                return Err(serde::de::Error::custom(format!(
                                    "duplicate field `{key}`"
                                )));
                            }
                            let value = map.next_value::<json_value::JsonValue>()?.0;
                            extra.insert(key, value);
                        }
                    }
                }

                let r#type = kind.ok_or_else(|| serde::de::Error::missing_field("type"))?;
                Ok(DecisionQuestion {
                    r#type,
                    instructions,
                    criteria,
                    extra,
                })
            }
        }

        deserializer.deserialize_map(QuestionVisitor)
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DecisionRequest {
    #[serde(deserialize_with = "json_value::deserialize")]
    pub input: Value,
    pub questions: HashMap<String, DecisionQuestion>,
    pub model: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ChoiceResult {
    pub choice: String,
    #[serde(default)]
    pub confidence: Option<f64>,
    #[serde(default)]
    pub probabilities: Option<HashMap<String, f64>>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ScoreResult {
    pub score: f64,
    #[serde(default)]
    pub confidence: Option<f64>,
    #[serde(default)]
    pub probabilities: Option<HashMap<String, f64>>,
    #[serde(default)]
    pub legend: Option<HashMap<String, String>>,
}

#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct DecisionsSessionOptions {
    /// Optional session-level default model override (`SET decisions.model = '...'`).
    /// `None` uses the registered provider's default model.
    pub model: Option<String>,
    pub on_error: DecisionOnError,
}
