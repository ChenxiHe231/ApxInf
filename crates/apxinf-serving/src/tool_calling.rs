//! Request validation and conversion of model-native tool calls to OpenAI calls.

use std::collections::{BTreeMap, BTreeSet};

use serde_json::{Map, Value};

use crate::error::ApiError;
use crate::protocol::{FunctionCall, FunctionDefinition, ToolCall, ToolDefinition};

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ToolChoice {
    None,
    Auto,
    Required,
    Function(String),
}

#[derive(Clone, Debug)]
pub struct ToolRegistry {
    definitions: BTreeMap<String, FunctionDefinition>,
}

#[derive(Debug, PartialEq)]
pub struct ParsedAssistant {
    pub content: Option<String>,
    pub tool_calls: Vec<ToolCall>,
}

impl ToolRegistry {
    pub fn validate(tools: &[ToolDefinition]) -> Result<Self, ApiError> {
        let mut definitions = BTreeMap::new();
        for (index, tool) in tools.iter().enumerate() {
            if tool.kind != "function" {
                return Err(ApiError::invalid(
                    format!("tools[{index}].type must be 'function'"),
                    Some(format!("tools[{index}].type")),
                ));
            }
            let name = tool.function.name.trim();
            if !valid_identifier(name) {
                return Err(ApiError::invalid(
                    format!("tools[{index}].function.name is invalid"),
                    Some(format!("tools[{index}].function.name")),
                ));
            }
            validate_root_schema(&tool.function.parameters).map_err(|message| {
                ApiError::invalid(
                    format!("tools[{index}].function.parameters: {message}"),
                    Some(format!("tools[{index}].function.parameters")),
                )
            })?;
            if definitions
                .insert(name.to_owned(), tool.function.clone())
                .is_some()
            {
                return Err(ApiError::invalid(
                    format!("duplicate tool name: {name}"),
                    Some("tools".to_owned()),
                ));
            }
        }
        Ok(Self { definitions })
    }

    pub fn names(&self) -> BTreeSet<&str> {
        self.definitions.keys().map(String::as_str).collect()
    }

    fn get(&self, name: &str) -> Option<&FunctionDefinition> {
        self.definitions.get(name)
    }
}

pub fn validate_tool_choice(
    raw: Option<&Value>,
    registry: &ToolRegistry,
) -> Result<ToolChoice, ApiError> {
    let names = registry.names();
    match raw {
        None => Ok(if names.is_empty() {
            ToolChoice::None
        } else {
            ToolChoice::Auto
        }),
        Some(Value::String(value)) if value == "none" => Ok(ToolChoice::None),
        Some(Value::String(value)) if value == "auto" => {
            require_tools(&names, "auto")?;
            Ok(ToolChoice::Auto)
        }
        Some(Value::String(value)) if value == "required" => {
            require_tools(&names, "required")?;
            Ok(ToolChoice::Required)
        }
        Some(Value::String(value)) if names.contains(value.as_str()) => {
            Ok(ToolChoice::Function(value.clone()))
        }
        Some(Value::Object(object)) => {
            if object.get("type").and_then(Value::as_str) != Some("function") {
                return Err(ApiError::invalid(
                    "tool_choice.type must be 'function'",
                    Some("tool_choice".to_owned()),
                ));
            }
            let name = object
                .get("function")
                .and_then(Value::as_object)
                .and_then(|function| function.get("name"))
                .and_then(Value::as_str)
                .ok_or_else(|| {
                    ApiError::invalid(
                        "tool_choice.function.name must be a string",
                        Some("tool_choice".to_owned()),
                    )
                })?;
            if !names.contains(name) {
                return Err(ApiError::invalid(
                    format!("unknown forced tool name: {name}"),
                    Some("tool_choice".to_owned()),
                ));
            }
            Ok(ToolChoice::Function(name.to_owned()))
        }
        _ => Err(ApiError::invalid(
            "tool_choice must be 'none', 'auto', 'required', a tool name, or a function choice",
            Some("tool_choice".to_owned()),
        )),
    }
}

fn require_tools(names: &BTreeSet<&str>, choice: &str) -> Result<(), ApiError> {
    if names.is_empty() {
        Err(ApiError::invalid(
            format!("tool_choice '{choice}' requires at least one tool"),
            Some("tool_choice".to_owned()),
        ))
    } else {
        Ok(())
    }
}

/// Parse Qwen XML parameters and Qwen JSON tool-call bodies.
///
/// These are model-internal formats; callers serialize only OpenAI `tool_calls`.
///
/// Natural-language content may precede the first call. Nothing except
/// whitespace may follow the final call, which prevents accidental execution of
/// malformed or prompt-injected suffixes.
pub fn parse_qwen3_xml(
    text: &str,
    registry: &ToolRegistry,
    choice: &ToolChoice,
) -> Result<ParsedAssistant, ApiError> {
    let first = text.find("<tool_call>");
    if first.is_none() {
        if contains_tool_marker(text) {
            return Err(protocol_error("malformed Qwen tool-call marker"));
        }
        if matches!(choice, ToolChoice::Required | ToolChoice::Function(_)) {
            return Err(protocol_error(
                "the selected tool_choice did not produce a tool call",
            ));
        }
        return Ok(ParsedAssistant {
            content: nonempty(text),
            tool_calls: Vec::new(),
        });
    }
    if matches!(choice, ToolChoice::None) {
        return Err(protocol_error(
            "the model emitted a tool call while tool_choice was 'none'",
        ));
    }

    let first = first.expect("checked above");
    if contains_tool_marker(&text[..first]) {
        return Err(protocol_error(
            "malformed marker before the first tool call",
        ));
    }
    let prefix = nonempty(&text[..first]);
    let mut cursor = Cursor::new(&text[first..]);
    let mut calls = Vec::new();
    while cursor.remaining().trim_start().starts_with("<tool_call>") {
        cursor.skip_ws();
        cursor.expect("<tool_call>")?;
        cursor.skip_ws();
        let (name, arguments) = if cursor.remaining().starts_with('{') {
            // Consume a JSON value rather than searching for </tool_call>:
            // that text is also legal inside a JSON string argument.
            let mut values =
                serde_json::Deserializer::from_str(cursor.remaining()).into_iter::<Value>();
            let value = values
                .next()
                .ok_or_else(|| protocol_error("missing JSON tool call"))?
                .map_err(|error| protocol_error(format!("invalid JSON tool call: {error}")))?;
            cursor.offset += values.byte_offset();
            let name = value
                .get("name")
                .and_then(Value::as_str)
                .ok_or_else(|| protocol_error("JSON tool call requires a function name"))?
                .to_owned();
            let arguments = value
                .get("arguments")
                .and_then(Value::as_object)
                .ok_or_else(|| protocol_error("JSON tool-call arguments must be an object"))?
                .clone();
            (name, arguments)
        } else {
            parse_xml_function(&mut cursor, registry)?
        };
        if !valid_identifier(&name) {
            return Err(protocol_error("invalid function name in tool call"));
        }
        // Lenient mode (APXINF_TOOL_CALL_LENIENT=1) mirrors vLLM/TRT-LLM parsers:
        // unknown functions and schema mismatches are passed to the client, which
        // returns a tool error the model can recover from, instead of aborting the
        // whole response.
        let lenient = tool_call_lenient();
        let definition = match registry.get(&name) {
            Some(definition) => Some(definition),
            None if lenient => None,
            None => {
                return Err(protocol_error(format!(
                    "model called unknown function '{name}'"
                )))
            }
        };
        if let ToolChoice::Function(required) = choice {
            if required != &name {
                return Err(protocol_error(format!(
                    "model called '{name}' but tool_choice requires '{required}'"
                )));
            }
        }

        cursor.skip_ws();
        cursor.expect("</tool_call>")?;
        if let Some(definition) = definition {
            if let Err(reason) = validate_arguments(&name, &arguments, &definition.parameters) {
                if !lenient {
                    return Err(protocol_error(reason));
                }
                eprintln!("[tool-call] schema mismatch passed through: {reason}");
            }
        } else {
            eprintln!("[tool-call] unknown function passed through: {name}");
        }
        calls.push(ToolCall {
            id: String::new(),
            kind: "function".into(),
            function: FunctionCall {
                name,
                arguments: serde_json::to_string(&arguments)
                    .map_err(|error| protocol_error(error.to_string()))?,
            },
        });
        cursor.skip_ws();
    }
    if !cursor.remaining().is_empty() {
        return Err(protocol_error(
            "only whitespace may follow the final Qwen tool call",
        ));
    }
    if calls.is_empty() {
        return Err(protocol_error("no complete Qwen tool call was found"));
    }

    Ok(ParsedAssistant {
        content: prefix,
        tool_calls: calls,
    })
}

fn parse_xml_function(
    cursor: &mut Cursor<'_>,
    registry: &ToolRegistry,
) -> Result<(String, Map<String, Value>), ApiError> {
    cursor.expect("<function=")?;
    let name = cursor.take_until(">")?.trim().to_owned();
    let definition = registry.get(&name);
    let mut arguments = Map::new();
    loop {
        cursor.skip_ws();
        if cursor.remaining().starts_with("</function>") {
            break;
        }
        cursor.expect("<parameter=")?;
        let parameter = cursor.take_until(">")?.trim().to_owned();
        if !valid_identifier(&parameter) {
            return Err(protocol_error("invalid parameter name in tool call"));
        }
        let raw = cursor.take_until("</parameter>")?.trim();
        let declared = definition.and_then(|d| parameter_type(&d.parameters, &parameter));
        // XML parameter values are text. A schema-declared string such as an
        // ID, "true", or "null" must never be coerced into a JSON scalar.
        let value = if declared == Some("string") {
            Value::String(raw.to_owned())
        } else {
            serde_json::from_str(raw).unwrap_or_else(|_| Value::String(raw.to_owned()))
        };
        if arguments.insert(parameter.clone(), value).is_some() {
            return Err(protocol_error(format!(
                "duplicate parameter '{parameter}' in call to '{name}'"
            )));
        }
    }
    cursor.expect("</function>")?;
    Ok((name, arguments))
}

// The streaming adapter must withhold every protocol marker, including a
// malformed marker, until it can convert the call or return a JSON error.
pub(crate) const TOOL_MARKERS: &[&str] = &[
    "<tool_call",
    "</tool_call",
    "<function=",
    "</function>",
    "<parameter=",
    "</parameter>",
];

fn tool_call_lenient() -> bool {
    std::env::var("APXINF_TOOL_CALL_LENIENT").is_ok_and(|v| v == "1")
}

fn parameter_type<'s>(schema: &'s Value, parameter: &str) -> Option<&'s str> {
    schema
        .get("properties")?
        .get(parameter)?
        .get("type")?
        .as_str()
}

fn protocol_error(message: impl Into<String>) -> ApiError {
    ApiError::internal(format!("tool protocol error: {}", message.into()))
}

fn contains_tool_marker(text: &str) -> bool {
    TOOL_MARKERS.iter().any(|marker| text.contains(marker))
}

fn nonempty(text: &str) -> Option<String> {
    let text = text.trim();
    (!text.is_empty()).then(|| text.to_owned())
}

fn valid_identifier(value: &str) -> bool {
    !value.is_empty()
        && value
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || b"_.:-".contains(&byte))
}

fn validate_root_schema(schema: &Value) -> Result<(), String> {
    let object = schema.as_object().ok_or("schema must be an object")?;
    if object
        .get("type")
        .and_then(Value::as_str)
        .unwrap_or("object")
        != "object"
    {
        return Err("top-level schema type must be 'object'".into());
    }
    if let Some(properties) = object.get("properties") {
        let properties = properties
            .as_object()
            .ok_or("schema.properties must be an object")?;
        for (name, property) in properties {
            if !valid_identifier(name) {
                return Err(format!("invalid property name '{name}'"));
            }
            if !property.is_object() {
                return Err(format!("property '{name}' schema must be an object"));
            }
        }
    }
    if let Some(required) = object.get("required") {
        let required = required
            .as_array()
            .ok_or("schema.required must be an array")?;
        if required.iter().any(|name| !name.is_string()) {
            return Err("schema.required entries must be strings".into());
        }
        let properties = object
            .get("properties")
            .and_then(Value::as_object)
            .cloned()
            .unwrap_or_default();
        for name in required {
            let name = name.as_str().expect("validated above");
            if !properties.contains_key(name) {
                return Err(format!("required property '{name}' is not declared"));
            }
        }
    }
    Ok(())
}

fn validate_arguments(
    name: &str,
    arguments: &Map<String, Value>,
    schema: &Value,
) -> Result<(), String> {
    let schema = schema.as_object().ok_or("tool schema must be an object")?;
    let properties = schema
        .get("properties")
        .and_then(Value::as_object)
        .cloned()
        .unwrap_or_default();
    let required = schema
        .get("required")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    for required in required {
        let required = required
            .as_str()
            .ok_or("tool schema required entries must be strings")?;
        if !arguments.contains_key(required) {
            return Err(format!(
                "call to '{name}' is missing required parameter '{required}'"
            ));
        }
    }
    let reject_extra = schema.get("additionalProperties").and_then(Value::as_bool) == Some(false);
    for (parameter, value) in arguments {
        let Some(property_schema) = properties.get(parameter) else {
            if reject_extra {
                return Err(format!(
                    "call to '{name}' has unknown parameter '{parameter}'"
                ));
            }
            continue;
        };
        validate_value(value, property_schema)
            .map_err(|reason| format!("parameter '{parameter}' in call to '{name}' {reason}"))?;
    }
    Ok(())
}

fn validate_value(value: &Value, schema: &Value) -> Result<(), String> {
    let schema = schema
        .as_object()
        .ok_or_else(|| "has a non-object schema".to_owned())?;
    if let Some(kind) = schema.get("type").and_then(Value::as_str) {
        let valid = match kind {
            "string" => value.is_string(),
            "integer" => value.as_i64().is_some() || value.as_u64().is_some(),
            "number" => value.is_number(),
            "boolean" => value.is_boolean(),
            "object" => value.is_object(),
            "array" => value.is_array(),
            "null" => value.is_null(),
            _ => return Err(format!("uses unsupported schema type '{kind}'")),
        };
        if !valid {
            return Err(format!("must have type '{kind}'"));
        }
        match (kind, value) {
            ("object", Value::Object(object)) => validate_object_value(object, schema)?,
            ("array", Value::Array(items)) => {
                if let Some(item_schema) = schema.get("items") {
                    for (index, item) in items.iter().enumerate() {
                        validate_value(item, item_schema)
                            .map_err(|reason| format!("array item {index} {reason}"))?;
                    }
                }
            }
            _ => {}
        }
    }
    if let Some(choices) = schema.get("enum").and_then(Value::as_array) {
        if !choices.contains(value) {
            return Err("is not one of the allowed enum values".into());
        }
    }
    Ok(())
}

fn validate_object_value(
    object: &Map<String, Value>,
    schema: &Map<String, Value>,
) -> Result<(), String> {
    let properties = schema
        .get("properties")
        .and_then(Value::as_object)
        .cloned()
        .unwrap_or_default();
    for required in schema
        .get("required")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
    {
        let required = required
            .as_str()
            .ok_or_else(|| "object required entries must be strings".to_owned())?;
        if !object.contains_key(required) {
            return Err(format!("is missing required property '{required}'"));
        }
    }
    let reject_extra = schema.get("additionalProperties").and_then(Value::as_bool) == Some(false);
    for (name, value) in object {
        match properties.get(name) {
            Some(property_schema) => validate_value(value, property_schema)
                .map_err(|reason| format!("property '{name}' {reason}"))?,
            None if reject_extra => return Err(format!("has unknown property '{name}'")),
            None => {}
        }
    }
    Ok(())
}

struct Cursor<'a> {
    source: &'a str,
    offset: usize,
}

impl<'a> Cursor<'a> {
    fn new(source: &'a str) -> Self {
        Self { source, offset: 0 }
    }

    fn remaining(&self) -> &'a str {
        &self.source[self.offset..]
    }

    fn skip_ws(&mut self) {
        let bytes = self.remaining().as_bytes();
        let count = bytes
            .iter()
            .take_while(|byte| byte.is_ascii_whitespace())
            .count();
        self.offset += count;
    }

    fn expect(&mut self, expected: &str) -> Result<(), ApiError> {
        if self.remaining().starts_with(expected) {
            self.offset += expected.len();
            Ok(())
        } else {
            Err(protocol_error(format!("expected '{expected}'")))
        }
    }

    fn take_until(&mut self, delimiter: &str) -> Result<&'a str, ApiError> {
        let end = self
            .remaining()
            .find(delimiter)
            .ok_or_else(|| protocol_error(format!("missing '{delimiter}'")))?;
        let value = &self.remaining()[..end];
        self.offset += end + delimiter.len();
        Ok(value)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn registry() -> ToolRegistry {
        ToolRegistry::validate(&[ToolDefinition {
            kind: "function".into(),
            function: FunctionDefinition {
                name: "weather.get".into(),
                description: None,
                parameters: serde_json::json!({
                    "type":"object",
                    "properties": {
                        "city":{"type":"string"},
                        "days":{"type":"integer"}
                    },
                    "required":["city"],
                    "additionalProperties":false
                }),
                strict: Some(true),
            },
        }])
        .unwrap()
    }

    #[test]
    fn parses_qwen_xml_and_validates_typed_arguments() {
        let parsed = parse_qwen3_xml(
            "checking\n<tool_call>\n<function=weather.get>\n<parameter=city>\n上海\n</parameter>\n<parameter=days>\n2\n</parameter>\n</function>\n</tool_call>",
            &registry(),
            &ToolChoice::Auto,
        )
        .unwrap();
        assert_eq!(parsed.content.as_deref(), Some("checking"));
        assert_eq!(parsed.tool_calls.len(), 1);
        assert_eq!(parsed.tool_calls[0].function.name, "weather.get");
        assert_eq!(
            serde_json::from_str::<Value>(&parsed.tool_calls[0].function.arguments).unwrap(),
            serde_json::json!({"city":"上海","days":2})
        );
    }

    #[test]
    fn preserves_xml_string_scalars_without_lenient_mode() {
        for raw in [
            "5000",
            "true",
            "false",
            "null",
            "1.25",
            "[1,2]",
            "{\"x\":1}",
            "\"quoted\"",
        ] {
            let output = format!("<tool_call><function=weather.get><parameter=city>{raw}</parameter></function></tool_call>");
            let parsed = parse_qwen3_xml(&output, &registry(), &ToolChoice::Auto).unwrap();
            let arguments: Value =
                serde_json::from_str(&parsed.tool_calls[0].function.arguments).unwrap();
            assert_eq!(arguments["city"], raw);
        }
    }

    #[test]
    fn converts_qwen_json_and_mixed_calls_to_openai_arguments() {
        let output = r#"checking
<tool_call>{"name":"weather.get","arguments":{"city":"上海 </tool_call>","days":2}}</tool_call>
<tool_call><function=weather.get><parameter=city>5000</parameter></function></tool_call>"#;
        let parsed = parse_qwen3_xml(output, &registry(), &ToolChoice::Required).unwrap();
        assert_eq!(parsed.content.as_deref(), Some("checking"));
        assert_eq!(parsed.tool_calls.len(), 2);
        let args: Value = serde_json::from_str(&parsed.tool_calls[0].function.arguments).unwrap();
        assert_eq!(
            args,
            serde_json::json!({"city":"上海 </tool_call>","days":2})
        );
    }

    #[test]
    fn json_calls_keep_strict_schema_and_tool_choice_checks() {
        for body in [
            r#"{"name":"weather.get","arguments":{"city":5000}}"#,
            r#"{"name":"weather.get","arguments":{}}"#,
            r#"{"name":"unknown","arguments":{"city":"上海"}}"#,
            r#"{"name":"weather.get","arguments":[]}"#,
            r#"{"name":"weather.get","arguments":{"city":"上海","days":"2"}}"#,
            r#"{"name":"weather.get","arguments":{"city":"上海","extra":true}}"#,
        ] {
            let output = format!("<tool_call>{body}</tool_call>");
            assert!(
                parse_qwen3_xml(&output, &registry(), &ToolChoice::Auto).is_err(),
                "accepted {output}"
            );
        }
        let output = r#"<tool_call>{"name":"weather.get","arguments":{"city":"上海"}}</tool_call>"#;
        for choice in [ToolChoice::None, ToolChoice::Function("other".into())] {
            assert!(parse_qwen3_xml(output, &registry(), &choice).is_err());
        }
    }

    #[test]
    fn rejects_missing_unknown_duplicate_and_trailing_data() {
        for output in [
            "<tool_call><function=weather.get></function></tool_call>",
            "<tool_call><function=unknown><parameter=city>x</parameter></function></tool_call>",
            "<tool_call><function=weather.get><parameter=city>x</parameter><parameter=city>y</parameter></function></tool_call>",
            "<tool_call><function=weather.get><parameter=city>x</parameter></function></tool_call> trailing",
            "<tool_call><function=weather.get><parameter=city>x</parameter><parameter=extra>y</parameter></function></tool_call>",
        ] {
            assert!(
                parse_qwen3_xml(output, &registry(), &ToolChoice::Auto).is_err(),
                "accepted {output}"
            );
        }
    }

    #[test]
    fn parses_multiple_calls_without_a_greedy_cross_call_match() {
        let call = "<tool_call><function=weather.get><parameter=city>上海</parameter></function></tool_call>";
        let output = format!("{call}\n{call}");
        let parsed = parse_qwen3_xml(&output, &registry(), &ToolChoice::Required).unwrap();
        assert_eq!(parsed.tool_calls.len(), 2);
        assert!(parsed.content.is_none());
    }

    #[test]
    fn rejects_partial_protocol_markers_even_when_no_call_opener_exists() {
        for output in [
            "plain </tool_call>",
            "<tool_call typo>",
            "<function=weather.get>",
            "<parameter=city>上海</parameter>",
        ] {
            assert!(
                parse_qwen3_xml(output, &registry(), &ToolChoice::Auto).is_err(),
                "accepted {output}"
            );
        }
    }

    #[test]
    fn enforces_none_required_and_forced_choices() {
        assert!(parse_qwen3_xml("plain answer", &registry(), &ToolChoice::Required).is_err());
        let call =
            "<tool_call><function=weather.get><parameter=city>x</parameter></function></tool_call>";
        assert!(parse_qwen3_xml(call, &registry(), &ToolChoice::None).is_err());
        assert!(parse_qwen3_xml(
            call,
            &registry(),
            &ToolChoice::Function("other.tool".into())
        )
        .is_err());
    }
}
