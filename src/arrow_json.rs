//! Streaming Arrow builders that materialize decision outputs row-by-row
//! directly into their final Arrow buffers without intermediate row vectors or
//! NDJSON serialization.

use std::sync::Arc;

use arrow::array::{
    ArrayRef, Float64Builder, MapBuilder, MapFieldNames, StringBuilder, StructArray,
};
use arrow::buffer::NullBuffer;
use arrow::datatypes::{DataType, Field, Fields};

use crate::contract::{ChoiceResult, ScoreResult};

fn map_field_names() -> MapFieldNames {
    MapFieldNames {
        entry: "entries".into(),
        key: "key".into(),
        value: "value".into(),
    }
}

fn compare_score_level_keys(a: &str, b: &str) -> std::cmp::Ordering {
    match (a.parse::<usize>(), b.parse::<usize>()) {
        (Ok(ai), Ok(bi)) => ai.cmp(&bi).then_with(|| a.cmp(b)),
        _ => a.cmp(b),
    }
}

fn checked_offset_add(total: usize, add: usize, label: &str) -> Result<usize, String> {
    let next = total
        .checked_add(add)
        .ok_or_else(|| format!("{label} exceeds Arrow 32-bit offset limit"))?;
    if next > i32::MAX as usize {
        return Err(format!(
            "{label} exceeds Arrow 32-bit offset limit; reduce datafusion.execution.batch_size"
        ));
    }
    Ok(next)
}

pub(crate) struct Utf8ColumnBuilder {
    builder: StringBuilder,
    total_bytes: usize,
}

impl Utf8ColumnBuilder {
    /// Fixed per-batch offset & validity buffer bytes pre-allocated on construction.
    pub(crate) fn fixed_batch_bytes(capacity: usize) -> usize {
        capacity
            .saturating_add(1)
            .saturating_mul(4)
            .saturating_add(capacity.div_ceil(8))
    }

    pub(crate) fn new(capacity: usize) -> Self {
        Self {
            builder: StringBuilder::with_capacity(capacity, 0),
            total_bytes: 0,
        }
    }

    /// Check 32-bit offset bounds and return the variable-width UTF-8 bytes to
    /// reserve before appending.
    pub(crate) fn check_and_add_bytes(&mut self, len: usize) -> Result<usize, String> {
        self.total_bytes = checked_offset_add(self.total_bytes, len, "decisions output batch")?;
        Ok(len)
    }

    pub(crate) fn append_value(&mut self, value: &str) {
        self.builder.append_value(value);
    }

    pub(crate) fn append_null(&mut self) {
        self.builder.append_null();
    }

    pub(crate) fn finish(mut self) -> ArrayRef {
        Arc::new(self.builder.finish())
    }
}

pub(crate) struct F64ColumnBuilder {
    builder: Float64Builder,
}

impl F64ColumnBuilder {
    /// Fixed per-batch Float64 values & validity buffer bytes pre-allocated on construction.
    pub(crate) fn fixed_batch_bytes(capacity: usize) -> usize {
        capacity
            .saturating_mul(8)
            .saturating_add(capacity.div_ceil(8))
    }

    pub(crate) fn new(capacity: usize) -> Self {
        Self {
            builder: Float64Builder::with_capacity(capacity),
        }
    }

    pub(crate) fn append_value(&mut self, value: f64) -> Result<(), String> {
        if !value.is_finite() {
            return Err("expected finite Float64 number".into());
        }
        self.builder.append_value(value);
        Ok(())
    }

    pub(crate) fn append_null(&mut self) {
        self.builder.append_null();
    }

    pub(crate) fn finish(mut self) -> ArrayRef {
        Arc::new(self.builder.finish())
    }
}

pub(crate) struct ChoiceColumnBuilder {
    choice: StringBuilder,
    confidence: Float64Builder,
    probabilities: MapBuilder<StringBuilder, Float64Builder>,
    validity: Vec<bool>,
    choice_bytes: usize,
    prob_key_bytes: usize,
    prob_entries: usize,
}

impl ChoiceColumnBuilder {
    /// Fixed per-batch offsets, confidence floats, map offsets, and validity bytes
    /// pre-allocated across the struct's children.
    pub(crate) fn fixed_batch_bytes(capacity: usize) -> usize {
        // choice offsets (4) + confidence f64 (8) + map offsets (4) + validity Vec<bool> (1) + null bitmaps
        capacity
            .saturating_add(1)
            .saturating_mul(8)
            .saturating_add(capacity.saturating_mul(9))
            .saturating_add(capacity.div_ceil(2))
    }

    pub(crate) fn new(capacity: usize) -> Self {
        Self {
            choice: StringBuilder::with_capacity(capacity, 0),
            confidence: Float64Builder::with_capacity(capacity),
            probabilities: MapBuilder::with_capacity(
                Some(map_field_names()),
                StringBuilder::with_capacity(0, 0),
                Float64Builder::with_capacity(0),
                capacity,
            ),
            validity: Vec::with_capacity(capacity),
            choice_bytes: 0,
            prob_key_bytes: 0,
            prob_entries: 0,
        }
    }

    /// Check 32-bit Arrow offset bounds across all variable-width children and
    /// return the incremental variable-width bytes to reserve before appending.
    pub(crate) fn check_and_account(&mut self, result: &ChoiceResult) -> Result<usize, String> {
        let next_choice_bytes = checked_offset_add(
            self.choice_bytes,
            result.choice.len(),
            "choice label buffer",
        )?;
        let mut next_prob_key_bytes = self.prob_key_bytes;
        let mut next_prob_entries = self.prob_entries;
        let mut prob_bytes: usize = 0;
        if let Some(probs) = &result.probabilities {
            next_prob_entries = checked_offset_add(
                next_prob_entries,
                probs.len(),
                "choice probabilities map entries",
            )?;
            for key in probs.keys() {
                next_prob_key_bytes = checked_offset_add(
                    next_prob_key_bytes,
                    key.len(),
                    "choice probabilities key buffer",
                )?;
                prob_bytes = prob_bytes.saturating_add(key.len().saturating_add(12));
            }
        }
        self.choice_bytes = next_choice_bytes;
        self.prob_key_bytes = next_prob_key_bytes;
        self.prob_entries = next_prob_entries;
        Ok(result.choice.len().saturating_add(prob_bytes))
    }

    pub(crate) fn append_value(&mut self, result: &ChoiceResult) -> Result<(), String> {
        self.choice.append_value(&result.choice);
        match result.confidence {
            Some(c) => self.confidence.append_value(c),
            None => self.confidence.append_null(),
        }
        match &result.probabilities {
            Some(probs) => {
                let mut entries: Vec<(&String, &f64)> = probs.iter().collect();
                entries.sort_by_key(|(a, _)| *a);
                for (key, prob) in entries {
                    self.probabilities.keys().append_value(key);
                    self.probabilities.values().append_value(*prob);
                }
                self.probabilities
                    .append(true)
                    .map_err(|e| format!("failed to append choice probabilities: {e}"))?;
            }
            None => {
                self.probabilities
                    .append(false)
                    .map_err(|e| format!("failed to append NULL choice probabilities: {e}"))?;
            }
        }
        self.validity.push(true);
        Ok(())
    }

    pub(crate) fn append_null(&mut self) -> Result<(), String> {
        self.choice.append_null();
        self.confidence.append_null();
        self.probabilities
            .append(false)
            .map_err(|e| format!("failed to append NULL choice probabilities: {e}"))?;
        self.validity.push(false);
        Ok(())
    }

    pub(crate) fn finish(mut self) -> Result<ArrayRef, String> {
        let nulls = self
            .validity
            .iter()
            .any(|v| !*v)
            .then(|| NullBuffer::from(self.validity));
        let choice_array: ArrayRef = Arc::new(self.choice.finish());
        let confidence_array: ArrayRef = Arc::new(self.confidence.finish());
        let prob_array: ArrayRef = Arc::new(self.probabilities.finish());
        let fields = Fields::from(vec![
            Field::new("choice", DataType::Utf8, true),
            Field::new("confidence", DataType::Float64, true),
            Field::new("probabilities", prob_array.data_type().clone(), true),
        ]);
        let struct_array = StructArray::try_new(
            fields,
            vec![choice_array, confidence_array, prob_array],
            nulls,
        )
        .map_err(|e| format!("failed to construct choice StructArray: {e}"))?;
        Ok(Arc::new(struct_array))
    }
}

pub(crate) struct ScoreColumnBuilder {
    score: Float64Builder,
    confidence: Float64Builder,
    probabilities: MapBuilder<StringBuilder, Float64Builder>,
    legend: MapBuilder<StringBuilder, StringBuilder>,
    validity: Vec<bool>,
    prob_key_bytes: usize,
    prob_entries: usize,
    legend_key_bytes: usize,
    legend_val_bytes: usize,
    legend_entries: usize,
}

impl ScoreColumnBuilder {
    /// Fixed per-batch floats, map offsets, and validity bytes pre-allocated
    /// across the struct's children.
    pub(crate) fn fixed_batch_bytes(capacity: usize) -> usize {
        // score f64 (8) + confidence f64 (8) + 2 map offsets (8) + validity Vec<bool> (1) + null bitmaps
        capacity
            .saturating_add(1)
            .saturating_mul(8)
            .saturating_add(capacity.saturating_mul(17))
            .saturating_add(capacity.div_ceil(2))
    }

    pub(crate) fn new(capacity: usize) -> Self {
        Self {
            score: Float64Builder::with_capacity(capacity),
            confidence: Float64Builder::with_capacity(capacity),
            probabilities: MapBuilder::with_capacity(
                Some(map_field_names()),
                StringBuilder::with_capacity(0, 0),
                Float64Builder::with_capacity(0),
                capacity,
            ),
            legend: MapBuilder::with_capacity(
                Some(map_field_names()),
                StringBuilder::with_capacity(0, 0),
                StringBuilder::with_capacity(0, 0),
                capacity,
            ),
            validity: Vec::with_capacity(capacity),
            prob_key_bytes: 0,
            prob_entries: 0,
            legend_key_bytes: 0,
            legend_val_bytes: 0,
            legend_entries: 0,
        }
    }

    /// Check 32-bit Arrow offset bounds across all variable-width children and
    /// return the incremental variable-width bytes to reserve before appending.
    pub(crate) fn check_and_account(&mut self, result: &ScoreResult) -> Result<usize, String> {
        let mut next_prob_key_bytes = self.prob_key_bytes;
        let mut next_prob_entries = self.prob_entries;
        let mut prob_bytes: usize = 0;
        if let Some(probs) = &result.probabilities {
            next_prob_entries = checked_offset_add(
                next_prob_entries,
                probs.len(),
                "score probabilities map entries",
            )?;
            for key in probs.keys() {
                next_prob_key_bytes = checked_offset_add(
                    next_prob_key_bytes,
                    key.len(),
                    "score probabilities key buffer",
                )?;
                prob_bytes = prob_bytes.saturating_add(key.len().saturating_add(12));
            }
        }
        let mut next_legend_key_bytes = self.legend_key_bytes;
        let mut next_legend_val_bytes = self.legend_val_bytes;
        let mut next_legend_entries = self.legend_entries;
        let mut legend_bytes: usize = 0;
        if let Some(legend) = &result.legend {
            next_legend_entries = checked_offset_add(
                next_legend_entries,
                legend.len(),
                "score legend map entries",
            )?;
            for (key, desc) in legend {
                next_legend_key_bytes = checked_offset_add(
                    next_legend_key_bytes,
                    key.len(),
                    "score legend key buffer",
                )?;
                next_legend_val_bytes = checked_offset_add(
                    next_legend_val_bytes,
                    desc.len(),
                    "score legend value buffer",
                )?;
                legend_bytes = legend_bytes
                    .saturating_add(key.len().saturating_add(desc.len()).saturating_add(8));
            }
        }
        self.prob_key_bytes = next_prob_key_bytes;
        self.prob_entries = next_prob_entries;
        self.legend_key_bytes = next_legend_key_bytes;
        self.legend_val_bytes = next_legend_val_bytes;
        self.legend_entries = next_legend_entries;
        Ok(prob_bytes.saturating_add(legend_bytes))
    }

    pub(crate) fn append_value(&mut self, result: &ScoreResult) -> Result<(), String> {
        self.score.append_value(result.score);
        match result.confidence {
            Some(c) => self.confidence.append_value(c),
            None => self.confidence.append_null(),
        }
        match &result.probabilities {
            Some(probs) => {
                let mut entries: Vec<(&String, &f64)> = probs.iter().collect();
                entries.sort_by(|(a, _), (b, _)| compare_score_level_keys(a, b));
                for (key, prob) in entries {
                    self.probabilities.keys().append_value(key);
                    self.probabilities.values().append_value(*prob);
                }
                self.probabilities
                    .append(true)
                    .map_err(|e| format!("failed to append score probabilities: {e}"))?;
            }
            None => {
                self.probabilities
                    .append(false)
                    .map_err(|e| format!("failed to append NULL score probabilities: {e}"))?;
            }
        }
        match &result.legend {
            Some(legend) => {
                let mut entries: Vec<(&String, &String)> = legend.iter().collect();
                entries.sort_by(|(a, _), (b, _)| compare_score_level_keys(a, b));
                for (key, desc) in entries {
                    self.legend.keys().append_value(key);
                    self.legend.values().append_value(desc);
                }
                self.legend
                    .append(true)
                    .map_err(|e| format!("failed to append score legend: {e}"))?;
            }
            None => {
                self.legend
                    .append(false)
                    .map_err(|e| format!("failed to append NULL score legend: {e}"))?;
            }
        }
        self.validity.push(true);
        Ok(())
    }

    pub(crate) fn append_null(&mut self) -> Result<(), String> {
        self.score.append_null();
        self.confidence.append_null();
        self.probabilities
            .append(false)
            .map_err(|e| format!("failed to append NULL score probabilities: {e}"))?;
        self.legend
            .append(false)
            .map_err(|e| format!("failed to append NULL score legend: {e}"))?;
        self.validity.push(false);
        Ok(())
    }

    pub(crate) fn finish(mut self) -> Result<ArrayRef, String> {
        let nulls = self
            .validity
            .iter()
            .any(|v| !*v)
            .then(|| NullBuffer::from(self.validity));
        let score_array: ArrayRef = Arc::new(self.score.finish());
        let confidence_array: ArrayRef = Arc::new(self.confidence.finish());
        let prob_array: ArrayRef = Arc::new(self.probabilities.finish());
        let legend_array: ArrayRef = Arc::new(self.legend.finish());
        let fields = Fields::from(vec![
            Field::new("score", DataType::Float64, true),
            Field::new("confidence", DataType::Float64, true),
            Field::new("probabilities", prob_array.data_type().clone(), true),
            Field::new("legend", legend_array.data_type().clone(), true),
        ]);
        let struct_array = StructArray::try_new(
            fields,
            vec![score_array, confidence_array, prob_array, legend_array],
            nulls,
        )
        .map_err(|e| format!("failed to construct score StructArray: {e}"))?;
        Ok(Arc::new(struct_array))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    #[test]
    fn choice_and_score_builders_reject_arrow_offset_overflow_without_panicking() {
        let mut choice_builder = ChoiceColumnBuilder::new(2);
        choice_builder.choice_bytes = i32::MAX as usize - 2;
        let choice = ChoiceResult {
            choice: "overflow".into(),
            confidence: Some(0.9),
            probabilities: None,
        };
        assert!(choice_builder.check_and_account(&choice).is_err());

        let mut score_builder = ScoreColumnBuilder::new(2);
        score_builder.legend_val_bytes = i32::MAX as usize - 2;
        let score = ScoreResult {
            score: 0.5,
            confidence: Some(0.9),
            probabilities: None,
            legend: Some(HashMap::from([("0".into(), "overflow".into())])),
        };
        assert!(score_builder.check_and_account(&score).is_err());
    }
}
