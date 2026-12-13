//! Calling JavaScript functions while a search runs.
//!
//! The searches cannot fail in the middle, but a function can throw or return nonsense.
//! [`Failure`] keeps the first such error; the search then stops without calling anything
//! again, and the binding throws the error.

use std::cell::RefCell;
use std::rc::Rc;

use heuristic_search::NonNegF64;
use js_sys::Function;
use wasm_bindgen::{JsCast, JsValue};

use crate::bridge::error;

/// The first error of the callbacks of one search or object. Clones share it.
///
/// It stays: an object whose search was cut off by an error has no meaningful state, so every
/// later call reports the same error.
#[derive(Debug, Clone, Default)]
pub struct Failure(Rc<RefCell<Option<JsValue>>>);

impl Failure {
    /// Returns `true` if a callback failed.
    #[must_use]
    pub fn happened(&self) -> bool {
        self.0.borrow().is_some()
    }

    /// The value of `result`, or `None` after keeping its error.
    pub fn catch<T>(&self, result: Result<T, JsValue>) -> Option<T> {
        match result {
            Ok(value) => Some(value),
            Err(error) => {
                self.0.borrow_mut().get_or_insert(error);

                None
            }
        }
    }

    /// Fails if a callback failed.
    ///
    /// # Errors
    ///
    /// Returns the first error of a callback.
    pub fn check(&self) -> Result<(), JsValue> {
        self.0.borrow().clone().map_or(Ok(()), Err)
    }
}

/// A JavaScript function that a search calls.
#[derive(Debug, Clone)]
pub struct Callback {
    /// What the function is for, for the error messages.
    name: String,
    /// The function.
    function: Function,
    /// Where its errors go.
    failure: Failure,
}

impl Callback {
    /// Wraps `value`.
    ///
    /// # Errors
    ///
    /// Returns an `Error` if `value` is not a function.
    pub fn new(name: &str, value: &JsValue, failure: &Failure) -> Result<Self, JsValue> {
        let function = value
            .dyn_ref::<Function>()
            .ok_or_else(|| error(format!("{name} must be a function")))?;

        Ok(Self {
            name: name.to_owned(),
            function: function.clone(),
            failure: failure.clone(),
        })
    }

    /// Calls the function and converts what it returns; `None` if this or an earlier call
    /// failed.
    pub fn call<T>(
        &self,
        arguments: &[JsValue],
        convert: impl FnOnce(&JsValue) -> Result<T, String>,
    ) -> Option<T> {
        if self.failure.happened() {
            return None;
        }

        let returned = match arguments {
            [one] => self.function.call1(&JsValue::UNDEFINED, one),
            [one, two] => self.function.call2(&JsValue::UNDEFINED, one, two),
            more => self
                .function
                .apply(&JsValue::UNDEFINED, &more.iter().collect()),
        };
        let value = self.failure.catch(returned)?;
        let converted = convert(&value)
            .map_err(|message| error(format!("{} returned a wrong value: {message}", self.name)));

        self.failure.catch(converted)
    }

    /// Calls the function for a yes or no; `false` if a call failed.
    #[must_use]
    pub fn test(&self, arguments: &[JsValue]) -> bool {
        self.call(arguments, |value| {
            value
                .as_bool()
                .ok_or_else(|| format!("expected a boolean, got {}", describe(value)))
        })
        .unwrap_or(false)
    }

    /// Calls the function for a cost that may be infinite; `None` for infinity or if a call
    /// failed.
    #[must_use]
    pub fn cost(&self, arguments: &[JsValue]) -> Option<NonNegF64> {
        self.call(arguments, cost)
            .filter(|cost| cost.get().is_finite())
    }

    /// Calls the function for a finite cost; zero if a call failed.
    #[must_use]
    pub fn finite_cost(&self, arguments: &[JsValue]) -> NonNegF64 {
        self.call(arguments, finite_cost).unwrap_or_default()
    }
}

/// The largest finite cost. The sum over a path through every vertex of the largest graph is
/// finite too.
pub const MAX_COST: f64 = 1e300;

/// Reads a cost, which may be infinite.
///
/// # Errors
///
/// Returns a message for anything but a number from 0 to [`MAX_COST`] or infinity, such as the
/// `undefined` of a missing `return`.
pub fn cost(value: &JsValue) -> Result<NonNegF64, String> {
    value
        .as_f64()
        .filter(|&cost| cost <= MAX_COST || cost.is_infinite())
        .and_then(NonNegF64::new)
        .ok_or_else(|| {
            format!(
                "expected a number from 0 to {MAX_COST:e} or Infinity, got {}",
                describe(value)
            )
        })
}

/// Reads a finite cost.
///
/// # Errors
///
/// Returns a message for anything but a number from 0 to [`MAX_COST`].
pub fn finite_cost(value: &JsValue) -> Result<NonNegF64, String> {
    cost(value)
        .ok()
        .filter(|cost| cost.get().is_finite())
        .ok_or_else(|| {
            format!(
                "expected a number from 0 to {MAX_COST:e}, got {}",
                describe(value)
            )
        })
}

/// A number itself, `null`, or what `typeof` says about `value`, for error messages.
#[must_use]
pub fn describe(value: &JsValue) -> String {
    if value.is_null() {
        return "null".into();
    }

    value.as_f64().map_or_else(
        || value.js_typeof().as_string().unwrap_or_default(),
        |number| number.to_string(),
    )
}
