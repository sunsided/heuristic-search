//! States and actions: numbers where possible, else any JSON value.

use std::hash::{Hash, Hasher};
use std::rc::Rc;

use heuristic_search::{GridStep, NonNegF64};
use js_sys::JSON;
use serde_json::{Value, json};
use wasm_bindgen::JsValue;

use crate::bridge::error;
use crate::callback::describe;
use crate::fields::whole;

/// The cost type of every search: JavaScript has only floats.
pub type Cost = NonNegF64;

/// A JavaScript value that is compared by its JSON text.
#[derive(Debug, Clone)]
pub struct Json(Rc<(String, JsValue)>);

impl Json {
    /// Wraps `value`.
    ///
    /// # Errors
    ///
    /// Returns a message if `value` has no JSON form, such as `undefined`.
    fn new(value: &JsValue) -> Result<Self, String> {
        let text = JSON::stringify(value)
            .ok()
            .and_then(|text| text.as_string())
            .ok_or_else(|| format!("expected a JSON value, got {}", describe(value)))?;

        Ok(Self(Rc::new((text, value.clone()))))
    }

    /// The JSON text.
    fn text(&self) -> &str {
        &self.0.0
    }

    /// A copy of the value.
    fn to_value(&self) -> Value {
        serde_json::from_str(self.text()).unwrap_or(Value::Null)
    }
}

impl PartialEq for Json {
    fn eq(&self, other: &Self) -> bool {
        self.text() == other.text()
    }
}

impl Eq for Json {}

impl Hash for Json {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.text().hash(state);
    }
}

/// A state of any graph.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum State {
    /// A whole number from 0, such as a vertex or a grid cell.
    Id(u32),
    /// Any other value.
    Json(Json),
}

impl State {
    /// Reads a state.
    ///
    /// # Errors
    ///
    /// Returns a message if `value` has no JSON form.
    pub fn new(value: &JsValue) -> Result<Self, String> {
        match whole(value) {
            Some(id) => Ok(Self::Id(id)),
            None => Json::new(value).map(Self::Json),
        }
    }

    /// Reads the argument `name`.
    ///
    /// # Errors
    ///
    /// Returns an `Error` if `value` has no JSON form.
    pub fn read(name: &str, value: &JsValue) -> Result<Self, JsValue> {
        Self::new(value).map_err(|message| error(format!("invalid {name}: {message}")))
    }

    /// The state as JavaScript passed it.
    #[must_use]
    pub fn to_js(&self) -> JsValue {
        match self {
            Self::Id(id) => (*id).into(),
            Self::Json(json) => json.0.1.clone(),
        }
    }

    /// The JSON form.
    #[must_use]
    pub fn to_value(&self) -> Value {
        match self {
            Self::Id(id) => json!(id),
            Self::Json(json) => json.to_value(),
        }
    }

    /// Orders numbers before other values, for a result that does not depend on hashes.
    #[must_use]
    pub fn sort_key(&self) -> (u32, &str) {
        match self {
            Self::Id(id) => (*id, ""),
            Self::Json(json) => (u32::MAX, json.text()),
        }
    }
}

/// The label of an edge in any graph.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum Action {
    /// A step on a grid.
    Step(GridStep),
    /// The index of an edge in its list.
    Edge(u32),
    /// What JavaScript calls the edge.
    Json(Json),
    /// JavaScript gave the edge no label.
    None,
}

impl Action {
    /// Reads the label of an edge. `undefined` is no label.
    ///
    /// # Errors
    ///
    /// Returns a message if `value` has no JSON form.
    pub fn new(value: &JsValue) -> Result<Self, String> {
        if value.is_undefined() {
            return Ok(Self::None);
        }

        Json::new(value).map(Self::Json)
    }

    /// The label as JavaScript sees it.
    #[must_use]
    pub fn to_js(&self) -> JsValue {
        match self {
            Self::Step((dx, dy)) => [*dx, *dy]
                .into_iter()
                .map(JsValue::from)
                .collect::<js_sys::Array>()
                .into(),
            Self::Edge(index) => (*index).into(),
            Self::Json(json) => json.0.1.clone(),
            Self::None => JsValue::NULL,
        }
    }

    /// The JSON form.
    #[must_use]
    pub fn to_value(&self) -> Value {
        match self {
            Self::Step(step) => json!(step),
            Self::Edge(index) => json!(index),
            Self::Json(json) => json.to_value(),
            Self::None => Value::Null,
        }
    }
}
