//! JSON field adapter that keeps serde_json's number and raw-value markers as
//! ordinary object fields, including when the input is `serde_json::from_value`.

use std::{
    collections::{BTreeMap, HashMap},
    hash::Hash,
};

use serde::{
    de::{DeserializeOwned, MapAccess, Visitor},
    Deserialize, Deserializer,
};
use serde_json::{value::RawValue, Map, Value};

pub fn deserialize<'de, D, T>(deserializer: D) -> Result<T, D::Error>
where
    D: Deserializer<'de>,
    T: JsonField,
{
    T::deserialize_json(deserializer)
}

pub trait JsonField: Sized {
    fn deserialize_json<'de, D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error>;
}

pub struct JsonValue(pub Value);

impl<'de> Deserialize<'de> for JsonValue {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        Value::deserialize_json(deserializer).map(Self)
    }
}

struct Field<T>(T);

impl<'de, T: JsonField> Deserialize<'de> for Field<T> {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        T::deserialize_json(deserializer).map(Self)
    }
}

impl JsonField for Value {
    fn deserialize_json<'de, D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let raw = Box::<RawValue>::deserialize(deserializer)?;
        parse_raw(&raw, 0).map_err(serde::de::Error::custom)
    }
}

impl<T: JsonField> JsonField for Option<T> {
    fn deserialize_json<'de, D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        Option::<Field<T>>::deserialize(deserializer).map(|value| value.map(|field| field.0))
    }
}

impl<T: JsonField> JsonField for Vec<T> {
    fn deserialize_json<'de, D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        Vec::<Field<T>>::deserialize(deserializer)
            .map(|values| values.into_iter().map(|field| field.0).collect())
    }
}

impl<K: DeserializeOwned + Eq + Hash, T: JsonField> JsonField for HashMap<K, T> {
    fn deserialize_json<'de, D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        HashMap::<K, Field<T>>::deserialize(deserializer).map(|values| {
            values
                .into_iter()
                .map(|(key, value)| (key, value.0))
                .collect()
        })
    }
}

impl<K: DeserializeOwned + Ord, T: JsonField> JsonField for BTreeMap<K, T> {
    fn deserialize_json<'de, D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        BTreeMap::<K, Field<T>>::deserialize(deserializer).map(|values| {
            values
                .into_iter()
                .map(|(key, value)| (key, value.0))
                .collect()
        })
    }
}

pub fn parse_value(text: &str) -> serde_json::Result<Value> {
    let raw = serde_json::from_str::<&RawValue>(text)?;
    parse_raw(raw, 0)
}

/// Non-recursive strict RFC 8259 JSON grammar validator (O(n) time, O(depth)
/// heap, zero Rust stack recursion). Accepts RFC 8259 `\uXXXX` escapes (including
/// lone surrogates emitted by truncated UTF-16 JSON encoders) while rejecting
/// malformed tokens, unescaped control characters, invalid escapes, and trailing
/// non-whitespace bytes.
pub fn is_valid_json(text: &str) -> bool {
    is_valid_json_impl(text, false)
}

/// Non-recursive RFC 8259 JSON prefix validator for truncated error bodies:
/// validates all grammar up to end-of-input (rejecting trailing commas, invalid
/// numbers such as `1.e2`, malformed containers such as `[oops,`, and trailing
/// content after a closed root value) while permitting clean truncation at EOF.
pub fn is_valid_json_prefix(text: &str) -> bool {
    is_valid_json_impl(text, true)
}

fn is_valid_json_impl(text: &str, allow_eof: bool) -> bool {
    #[derive(Clone, Copy)]
    enum Container {
        Object,
        Array,
    }
    let bytes = text.as_bytes();
    let mut stack: Vec<Container> = Vec::new();
    let mut i = skip_ws(bytes, 0);
    if i == bytes.len() {
        return false;
    }

    loop {
        if i >= bytes.len() {
            return allow_eof;
        }
        match bytes[i] {
            b'{' => {
                i = skip_ws(bytes, i + 1);
                if i >= bytes.len() {
                    return allow_eof;
                }
                if bytes[i] == b'}' {
                    i += 1;
                } else {
                    if bytes[i] != b'"' {
                        return false;
                    }
                    match validate_json_string(bytes, i) {
                        Some(next) => i = skip_ws(bytes, next),
                        None => return allow_eof && is_valid_json_string_prefix(bytes, i),
                    }
                    if i >= bytes.len() {
                        return allow_eof;
                    }
                    if bytes[i] != b':' {
                        return false;
                    }
                    i = skip_ws(bytes, i + 1);
                    stack.push(Container::Object);
                    continue;
                }
            }
            b'[' => {
                i = skip_ws(bytes, i + 1);
                if i >= bytes.len() {
                    return allow_eof;
                }
                if bytes[i] == b']' {
                    i += 1;
                } else {
                    stack.push(Container::Array);
                    continue;
                }
            }
            b'"' => match validate_json_string(bytes, i) {
                Some(next) => i = next,
                None => return allow_eof && is_valid_json_string_prefix(bytes, i),
            },
            b't' => {
                if bytes[i..].starts_with(b"true") {
                    i += 4;
                } else {
                    return allow_eof && b"true".starts_with(&bytes[i..]);
                }
            }
            b'f' => {
                if bytes[i..].starts_with(b"false") {
                    i += 5;
                } else {
                    return allow_eof && b"false".starts_with(&bytes[i..]);
                }
            }
            b'n' => {
                if bytes[i..].starts_with(b"null") {
                    i += 4;
                } else {
                    return allow_eof && b"null".starts_with(&bytes[i..]);
                }
            }
            b'-' | b'0'..=b'9' => match validate_json_number_mode(bytes, i, allow_eof) {
                NumberOutcome::Complete(next) => i = next,
                NumberOutcome::ValidPrefixAtEof => return true,
                NumberOutcome::Invalid => return false,
            },
            _ => return false,
        }

        loop {
            i = skip_ws(bytes, i);
            match stack.last().copied() {
                None => return i == bytes.len(),
                Some(Container::Array) => {
                    if i >= bytes.len() {
                        return allow_eof;
                    }
                    match bytes[i] {
                        b']' => {
                            stack.pop();
                            i += 1;
                        }
                        b',' => {
                            i = skip_ws(bytes, i + 1);
                            if i >= bytes.len() {
                                return allow_eof;
                            }
                            if bytes[i] == b']' {
                                return false;
                            }
                            break;
                        }
                        _ => return false,
                    }
                }
                Some(Container::Object) => {
                    if i >= bytes.len() {
                        return allow_eof;
                    }
                    match bytes[i] {
                        b'}' => {
                            stack.pop();
                            i += 1;
                        }
                        b',' => {
                            i = skip_ws(bytes, i + 1);
                            if i >= bytes.len() {
                                return allow_eof;
                            }
                            if bytes[i] != b'"' {
                                return false;
                            }
                            match validate_json_string(bytes, i) {
                                Some(next) => i = skip_ws(bytes, next),
                                None => {
                                    return allow_eof && is_valid_json_string_prefix(bytes, i);
                                }
                            }
                            if i >= bytes.len() {
                                return allow_eof;
                            }
                            if bytes[i] != b':' {
                                return false;
                            }
                            i = skip_ws(bytes, i + 1);
                            break;
                        }
                        _ => return false,
                    }
                }
            }
        }
    }
}

/// Decode a byte buffer as UTF-8, tolerating an incomplete trailing multi-byte
/// UTF-8 sequence when `truncated` is true (e.g. a response cut at a byte cap).
pub fn valid_utf8_prefix(bytes: &[u8], truncated: bool) -> Option<&str> {
    match std::str::from_utf8(bytes) {
        Ok(text) => Some(text),
        Err(err) if truncated && err.error_len().is_none() => {
            std::str::from_utf8(&bytes[..err.valid_up_to()]).ok()
        }
        Err(_) => None,
    }
}

/// Result of extracting an object field from a JSON object (complete or truncated prefix).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FieldSlice<'a> {
    Complete(&'a str),
    Truncated(&'a str),
}

impl<'a> FieldSlice<'a> {
    pub fn as_str(self) -> &'a str {
        match self {
            Self::Complete(s) | Self::Truncated(s) => s,
        }
    }
}

/// Iteratively extract the raw JSON slice for a top-level field of a JSON object
/// without recursing into sibling fields. Returns the last occurrence if repeated.
pub fn extract_object_field<'a>(text: &'a str, target_key: &str) -> Option<&'a str> {
    extract_all_object_fields(text, target_key, false)
        .into_iter()
        .last()
        .map(FieldSlice::as_str)
}

/// Extract ALL occurrences of `target_key` in a JSON object (preserving duplicate
/// keys and, when `allow_truncated` is true, present-but-truncated values at EOF).
/// Callers must validate `text` with [`is_valid_json`] or [`is_valid_json_prefix`] first.
pub fn extract_all_object_fields<'a>(
    text: &'a str,
    target_key: &str,
    allow_truncated: bool,
) -> Vec<FieldSlice<'a>> {
    let bytes = text.as_bytes();
    let mut found = Vec::new();
    let mut i = skip_ws(bytes, 0);
    if bytes.get(i) != Some(&b'{') {
        return found;
    }
    i += 1;
    loop {
        i = skip_ws(bytes, i);
        if bytes.get(i) == Some(&b'}') {
            break;
        }
        if i >= bytes.len() || bytes[i] != b'"' {
            break;
        }
        let Some(key_end) = validate_json_string(bytes, i) else {
            break;
        };
        // An undecodable sibling key (e.g. containing a lone UTF-16 surrogate)
        // is simply not the target key rather than failing the whole scan.
        let is_target = serde_json::from_str::<String>(&text[i..key_end])
            .ok()
            .as_deref()
            == Some(target_key);
        i = skip_ws(bytes, key_end);
        if i >= bytes.len() {
            if allow_truncated && is_target {
                found.push(FieldSlice::Truncated(""));
            }
            break;
        }
        if bytes[i] != b':' {
            break;
        }
        i = skip_ws(bytes, i + 1);
        if i >= bytes.len() {
            if allow_truncated && is_target {
                found.push(FieldSlice::Truncated(""));
            }
            break;
        }
        let val_start = i;
        let Some(val_end) = skip_json_value(bytes, val_start) else {
            if allow_truncated && is_target {
                found.push(FieldSlice::Truncated(&text[val_start..]));
            }
            break;
        };
        if allow_truncated
            && val_end == bytes.len()
            && !matches!(bytes[val_start], b'"' | b'{' | b'[')
        {
            if is_target {
                let slice = &text[val_start..val_end];
                if is_valid_json(slice) {
                    found.push(FieldSlice::Complete(slice));
                } else {
                    found.push(FieldSlice::Truncated(slice));
                }
            }
            break;
        }
        if is_target {
            found.push(FieldSlice::Complete(&text[val_start..val_end]));
        }
        i = skip_ws(bytes, val_end);
        match bytes.get(i) {
            Some(&b',') => i += 1,
            _ => break,
        }
    }
    found
}

/// Stream over every top-level element of a JSON array in O(1) auxiliary memory
/// without capping element count (callers must validate `text` with
/// [`is_valid_json`] or [`is_valid_json_prefix`] first).
pub fn for_each_array_element<'a>(
    text: &'a str,
    allow_truncated: bool,
    mut visit: impl FnMut(&'a str),
) {
    let bytes = text.as_bytes();
    let mut i = skip_ws(bytes, 0);
    if bytes.get(i) != Some(&b'[') {
        return;
    }
    i += 1;
    i = skip_ws(bytes, i);
    if bytes.get(i) == Some(&b']') {
        return;
    }
    loop {
        let val_start = skip_ws(bytes, i);
        if val_start >= bytes.len() {
            return;
        }
        let Some(val_end) = skip_json_value(bytes, val_start) else {
            if allow_truncated && bytes[val_start] == b'{' {
                visit(&text[val_start..]);
            }
            return;
        };
        visit(&text[val_start..val_end]);
        i = skip_ws(bytes, val_end);
        match bytes.get(i) {
            Some(&b',') => i += 1,
            _ => return,
        }
    }
}

/// Iteratively extract up to `max_items` top-level raw JSON slices from a JSON
/// array without recursing into nested elements.
pub fn extract_array_elements(text: &str, max_items: usize) -> Option<Vec<&str>> {
    extract_array_elements_impl(text, max_items, false)
}

/// Prefix variant of [`extract_array_elements`] for truncated error bodies that
/// have already passed [`is_valid_json_prefix`].
pub fn extract_array_elements_prefix(text: &str, max_items: usize) -> Option<Vec<&str>> {
    extract_array_elements_impl(text, max_items, true)
}

fn extract_array_elements_impl(
    text: &str,
    max_items: usize,
    allow_truncated: bool,
) -> Option<Vec<&str>> {
    let bytes = text.as_bytes();
    let mut i = skip_ws(bytes, 0);
    if bytes.get(i) != Some(&b'[') {
        return None;
    }
    i += 1;
    i = skip_ws(bytes, i);
    if bytes.get(i) == Some(&b']') {
        return Some(Vec::new());
    }
    let mut items = Vec::with_capacity(max_items.min(16));
    while items.len() < max_items {
        let val_start = skip_ws(bytes, i);
        if val_start >= bytes.len() {
            return if allow_truncated { Some(items) } else { None };
        }
        let Some(val_end) = skip_json_value(bytes, val_start) else {
            if allow_truncated && bytes[val_start] == b'{' {
                items.push(&text[val_start..]);
                return Some(items);
            }
            return if allow_truncated { Some(items) } else { None };
        };
        items.push(&text[val_start..val_end]);
        i = skip_ws(bytes, val_end);
        match bytes.get(i) {
            Some(&b',') => i += 1,
            Some(&b']') => return Some(items),
            None if allow_truncated => return Some(items),
            _ => return None,
        }
    }
    Some(items)
}

/// Returns true iff `slice` is a valid JSON string containing at least one
/// non-whitespace character, in O(1) auxiliary memory (including strings
/// truncated mid-surrogate such as `"bad \ud83d"`).
pub fn is_non_empty_json_string(slice: &str) -> bool {
    let trimmed = slice.trim();
    let bytes = trimmed.as_bytes();
    if validate_json_string(bytes, 0) != Some(bytes.len()) {
        return false;
    }
    let inner = &trimmed[1..trimmed.len() - 1];
    let mut chars = inner.chars();
    while let Some(ch) = chars.next() {
        if ch == '\\' {
            match chars.next() {
                Some('t' | 'n' | 'r' | 'f') => continue,
                Some('u') => {
                    let mut val = 0u32;
                    for _ in 0..4 {
                        let d = chars.next().and_then(|c| c.to_digit(16)).unwrap_or(0);
                        val = (val << 4) | d;
                    }
                    // Lone surrogate halves (0xD800..=0xDFFF) and non-whitespace code points
                    // both represent non-empty content (no supplementary plane char is whitespace).
                    if char::from_u32(val).is_none_or(|c| !c.is_whitespace()) {
                        return true;
                    }
                }
                Some(_) => return true,
                None => return false,
            }
        } else if !ch.is_whitespace() {
            return true;
        }
    }
    false
}

/// Stream through a JSON array in O(1) memory, returning true on the first
/// element that is a non-empty, non-whitespace JSON string.
pub fn array_has_non_empty_string(text: &str) -> bool {
    let bytes = text.as_bytes();
    let mut i = skip_ws(bytes, 0);
    if bytes.get(i) != Some(&b'[') {
        return false;
    }
    i += 1;
    loop {
        i = skip_ws(bytes, i);
        if bytes.get(i) == Some(&b']') {
            return false;
        }
        let Some(val_end) = skip_json_value(bytes, i) else {
            return false;
        };
        if is_non_empty_json_string(&text[i..val_end]) {
            return true;
        }
        i = skip_ws(bytes, val_end);
        match bytes.get(i) {
            Some(&b',') => i += 1,
            Some(&b']') => return false,
            _ => return false,
        }
    }
}

/// Parse a raw JSON string slice (e.g. `"foo"`), returning `None` if it is not a string.
pub fn parse_json_str_slice(slice: &str) -> Option<String> {
    serde_json::from_str::<String>(slice).ok()
}

/// Parse a raw JSON unsigned integer slice, returning `None` if it is not a u64.
pub fn parse_json_u64_slice(slice: &str) -> Option<u64> {
    serde_json::from_str::<u64>(slice).ok()
}

/// Parse a raw JSON floating-point slice, returning `None` if it is not an f64.
pub fn parse_json_f64_slice(slice: &str) -> Option<f64> {
    serde_json::from_str::<f64>(slice).ok()
}

/// Iteratively scan ALL occurrences of `text[top_key][child_key]` in a JSON
/// object without recursing on arbitrary sibling fields, returning the first
/// non-empty string found so duplicate keys or >127-level extension fields
/// never bypass top-level safety checks.
pub fn extract_top_level_nested_str(text: &str, top_key: &str, child_key: &str) -> Option<String> {
    for top in extract_all_object_fields(text, top_key, false) {
        for child in extract_all_object_fields(top.as_str(), child_key, false) {
            let slice = child.as_str();
            if is_non_empty_json_string(slice) {
                return Some(
                    parse_json_str_slice(slice).unwrap_or_else(|| "policy_block".to_owned()),
                );
            }
        }
    }
    None
}

fn validate_json_string(bytes: &[u8], start: usize) -> Option<usize> {
    if bytes.get(start) != Some(&b'"') {
        return None;
    }
    let mut i = start + 1;
    while i < bytes.len() {
        match bytes[i] {
            0x00..=0x1F => return None,
            b'"' => return Some(i + 1),
            b'\\' => {
                i += 1;
                match *bytes.get(i)? {
                    b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't' => i += 1,
                    b'u' => {
                        let hex = bytes.get(i + 1..i + 5)?;
                        if !hex.iter().all(u8::is_ascii_hexdigit) {
                            return None;
                        }
                        i += 5;
                    }
                    _ => return None,
                }
            }
            _ => i += 1,
        }
    }
    None
}

fn is_valid_json_string_prefix(bytes: &[u8], start: usize) -> bool {
    if bytes.get(start) != Some(&b'"') {
        return false;
    }
    let mut i = start + 1;
    while i < bytes.len() {
        match bytes[i] {
            0x00..=0x1F | b'"' => return false,
            b'\\' => {
                i += 1;
                if i == bytes.len() {
                    return true;
                }
                match bytes[i] {
                    b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't' => i += 1,
                    b'u' => {
                        i += 1;
                        let end = (i + 4).min(bytes.len());
                        if !bytes[i..end].iter().all(u8::is_ascii_hexdigit) {
                            return false;
                        }
                        if end < i + 4 {
                            return true;
                        }
                        i = end;
                    }
                    _ => return false,
                }
            }
            _ => i += 1,
        }
    }
    true
}

enum NumberOutcome {
    Complete(usize),
    ValidPrefixAtEof,
    Invalid,
}

fn validate_json_number_mode(bytes: &[u8], start: usize, allow_eof: bool) -> NumberOutcome {
    let mut i = start;
    if bytes.get(i) == Some(&b'-') {
        i += 1;
        if i == bytes.len() {
            return if allow_eof {
                NumberOutcome::ValidPrefixAtEof
            } else {
                NumberOutcome::Invalid
            };
        }
    }
    match bytes.get(i) {
        Some(&b'0') => i += 1,
        Some(b'1'..=b'9') => {
            i += 1;
            while i < bytes.len() && bytes[i].is_ascii_digit() {
                i += 1;
            }
        }
        _ => return NumberOutcome::Invalid,
    }
    if bytes.get(i) == Some(&b'.') {
        i += 1;
        if i == bytes.len() {
            return if allow_eof {
                NumberOutcome::ValidPrefixAtEof
            } else {
                NumberOutcome::Invalid
            };
        }
        if !bytes[i].is_ascii_digit() {
            return NumberOutcome::Invalid;
        }
        while i < bytes.len() && bytes[i].is_ascii_digit() {
            i += 1;
        }
    }
    if matches!(bytes.get(i), Some(b'e' | b'E')) {
        i += 1;
        if i == bytes.len() {
            return if allow_eof {
                NumberOutcome::ValidPrefixAtEof
            } else {
                NumberOutcome::Invalid
            };
        }
        if matches!(bytes[i], b'+' | b'-') {
            i += 1;
            if i == bytes.len() {
                return if allow_eof {
                    NumberOutcome::ValidPrefixAtEof
                } else {
                    NumberOutcome::Invalid
                };
            }
        }
        if !bytes[i].is_ascii_digit() {
            return NumberOutcome::Invalid;
        }
        while i < bytes.len() && bytes[i].is_ascii_digit() {
            i += 1;
        }
    }
    NumberOutcome::Complete(i)
}

fn skip_ws(bytes: &[u8], mut i: usize) -> usize {
    while i < bytes.len() && matches!(bytes[i], b' ' | b'\t' | b'\n' | b'\r') {
        i += 1;
    }
    i
}

fn skip_json_string(bytes: &[u8], start: usize) -> Option<usize> {
    if bytes.get(start) != Some(&b'"') {
        return None;
    }
    let mut i = start + 1;
    while i < bytes.len() {
        match bytes[i] {
            b'\\' => {
                if i + 1 >= bytes.len() {
                    return None;
                }
                i += 2;
            }
            b'"' => return Some(i + 1),
            _ => i += 1,
        }
    }
    None
}

fn skip_json_value(bytes: &[u8], start: usize) -> Option<usize> {
    match bytes.get(start)? {
        b'"' => skip_json_string(bytes, start),
        b'{' | b'[' => {
            let mut depth: usize = 0;
            let mut i = start;
            while i < bytes.len() {
                match bytes[i] {
                    b'"' => i = skip_json_string(bytes, i)?,
                    b'{' | b'[' => {
                        depth += 1;
                        i += 1;
                    }
                    b'}' | b']' => {
                        depth = depth.checked_sub(1)?;
                        i += 1;
                        if depth == 0 {
                            return Some(i);
                        }
                    }
                    _ => i += 1,
                }
            }
            None
        }
        _ => {
            let mut i = start;
            while i < bytes.len()
                && !matches!(bytes[i], b',' | b'}' | b']' | b' ' | b'\t' | b'\n' | b'\r')
            {
                i += 1;
            }
            (i > start).then_some(i)
        }
    }
}

fn parse_raw(raw: &RawValue, depth: usize) -> serde_json::Result<Value> {
    if depth >= 127 && raw.get().starts_with(['{', '[']) {
        return Err(<serde_json::Error as serde::de::Error>::custom(
            "recursion limit exceeded",
        ));
    }
    match raw.get().as_bytes()[0] {
        b'{' => {
            let mut deserializer = serde_json::Deserializer::from_str(raw.get());
            deserializer.deserialize_map(ObjectVisitor { depth })
        }
        b'[' => serde_json::from_str::<Vec<Box<RawValue>>>(raw.get())?
            .into_iter()
            .map(|value| parse_raw(&value, depth + 1))
            .collect::<serde_json::Result<Vec<_>>>()
            .map(Value::Array),
        _ => serde_json::from_str(raw.get()),
    }
}

struct ObjectVisitor {
    depth: usize,
}

impl<'de> Visitor<'de> for ObjectVisitor {
    type Value = Value;

    fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str("a JSON object")
    }

    fn visit_map<M: MapAccess<'de>>(self, mut entries: M) -> Result<Value, M::Error> {
        let mut fields = Map::new();
        while let Some((name, raw)) = entries.next_entry::<String, Box<RawValue>>()? {
            fields.insert(
                name,
                parse_raw(&raw, self.depth + 1).map_err(serde::de::Error::custom)?,
            );
        }
        Ok(Value::Object(fields))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn truncated_prefix_extracts_code_at_every_cut_point_and_rejects_malformed() {
        let sample = r#"{"detail":{"code":"max_tokens_exceeded","limit":1234.5e+2,"ok":true,"flag":false,"none":null,"input":"hello \u0041 \ud83d world"}}"#;
        let code_end =
            sample.find("max_tokens_exceeded\"").unwrap() + "max_tokens_exceeded\"".len();
        for cut in code_end..=sample.len() {
            let prefix = &sample[..cut];
            assert!(
                is_valid_json_prefix(prefix),
                "cut {cut} ({prefix:?}) rejected valid prefix"
            );
            let detail = extract_all_object_fields(prefix, "detail", true)
                .into_iter()
                .last()
                .unwrap_or_else(|| panic!("cut {cut} ({prefix:?}) lost detail"));
            let code = extract_all_object_fields(detail.as_str(), "code", true)
                .into_iter()
                .last()
                .and_then(|f| parse_json_str_slice(f.as_str()));
            assert_eq!(
                code.as_deref(),
                Some("max_tokens_exceeded"),
                "cut {cut} ({prefix:?}) lost code"
            );
        }

        for bad in [
            r#"{"error":{"metadata":{"reasons":["x"]}}, garbage"#,
            r#"{"error":{"metadata":{"reasons":["x"]}}, "a" garbage"#,
            r#"{"error":{"metadata":{"reasons":["x"]}}} trailing garbage"#,
            r#"{"detail":{"code":"max_tokens_exceeded","x":garbage}}"#,
            r#"{"error":{"code":"moderation"},"extra":[oops,"#,
            r#"{"error":{"code":"moderation"},}"#,
            r#"{"error":{"code":"moderation"},"x":1.e2"#,
            r#"{"error":{"metadata":{"reasons":["x"]}},"z":{garbage"#,
            r#"{"error":{"metadata":{"reasons":["x"]}},"z":[1,,,garbage"#,
            r#"{"error":{"metadata":{"reasons":["x" garbage"#,
        ] {
            assert!(
                !is_valid_json_prefix(bad),
                "malformed truncated JSON should be rejected: {bad}"
            );
        }
    }
}
