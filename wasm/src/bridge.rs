//! Moving values between JavaScript and Rust ([`read`], [`write`]), and the [`Limit`] of a
//! search.

use heuristic_search::{Budget, Stats};
use js_sys::JSON;
use serde::Serialize;
use serde::de::DeserializeOwned;
use wasm_bindgen::prelude::*;

use crate::callback::Failure;

#[wasm_bindgen]
extern "C" {
    /// Milliseconds on a clock that never goes back. In browsers, workers and Node.
    #[wasm_bindgen(js_namespace = performance)]
    fn now() -> f64;
}

/// Turns a panic, which is a bug in the library, into a JavaScript exception with the
/// message instead of a bare `unreachable`.
#[wasm_bindgen(start)]
fn start() {
    std::panic::set_hook(Box::new(|info| {
        wasm_bindgen::throw_str(&format!("bug in heuristic-search: {info}"))
    }));
}

/// A JavaScript `Error` with `message`.
#[must_use]
#[expect(
    clippy::needless_pass_by_value,
    reason = "callers hand over messages, often as `map_err(error)`"
)]
pub fn error(message: impl ToString) -> JsValue {
    js_sys::Error::new(&message.to_string()).into()
}

/// Reads `value` as a `T`. `name` says what it is for the error message.
///
/// # Errors
///
/// Returns an `Error` if `value` is not what `T` expects.
pub fn read<T: DeserializeOwned>(name: &str, value: &JsValue) -> Result<T, JsValue> {
    // `undefined` and functions have no JSON form; `null` gives a fitting error message.
    let text = JSON::stringify(value)?.as_string();

    serde_json::from_str(text.as_deref().unwrap_or("null"))
        .map_err(|e| error(format!("invalid {name}: {e}")))
}

/// Writes `value` as a plain JavaScript value.
///
/// # Errors
///
/// Returns an `Error` if `value` has no JSON form.
pub fn write(value: &impl Serialize) -> Result<JsValue, JsValue> {
    let text = serde_json::to_string(value).map_err(error)?;

    JSON::parse(&text)
}

/// When a search stops early. One type for all searches keeps the binary small.
#[derive(Debug, Clone)]
pub struct Limit {
    /// The most expansions.
    max_expansions: Option<u64>,
    /// The time to stop at, on the clock of [`now`].
    deadline: Option<f64>,
    /// Stops the search once a callback has failed.
    failure: Failure,
}

impl Limit {
    /// The limit for a search that starts now.
    #[must_use]
    pub fn new(max_expansions: Option<u64>, timeout_ms: Option<f64>, failure: &Failure) -> Self {
        Self {
            max_expansions,
            deadline: timeout_ms.map(|timeout| now() + timeout),
            failure: failure.clone(),
        }
    }
}

impl Budget<Stats> for Limit {
    fn exhausted(&mut self, stats: &Stats) -> bool {
        self.failure.happened()
            || self.max_expansions.is_some_and(|max| stats.expanded >= max)
            || self.deadline.is_some_and(|deadline| now() >= deadline)
    }
}
