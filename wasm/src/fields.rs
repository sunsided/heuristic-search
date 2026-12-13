//! Reading the objects that hold a problem or options ([`Fields`]).
//!
//! They hold functions and graphs next to numbers, so they cannot cross the border as JSON.
//! Unknown names are errors, so that a typo does not go unnoticed.

use heuristic_search::{NonNegF64, Weight};
use js_sys::{Array, Object, Reflect};
use serde::de::DeserializeOwned;
use wasm_bindgen::{JsCast, JsValue};

use crate::bridge::{Limit, error, read};
use crate::callback::{Callback, Failure, MAX_COST, describe, finite_cost};

/// The fields that [`Fields::limit`] reads.
pub const LIMITS: [&str; 2] = ["maxExpansions", "timeoutMs"];

/// A JavaScript object whose fields are read one by one.
#[derive(Debug, Clone)]
pub struct Fields {
    /// What the object is, for the error messages.
    name: &'static str,
    /// The object; `undefined` has no fields.
    object: JsValue,
}

impl Fields {
    /// Reads `value`, which may be `undefined`. Its fields must be in one of the lists in
    /// `known`.
    ///
    /// # Errors
    ///
    /// Returns an `Error` if `value` is not an object or has an unknown field.
    pub fn new(name: &'static str, value: &JsValue, known: &[&[&str]]) -> Result<Self, JsValue> {
        let fields = Self {
            name,
            object: value.clone(),
        };
        if value.is_undefined() {
            return Ok(fields);
        }

        let object = value
            .dyn_ref::<Object>()
            .filter(|_| !Array::is_array(value) && !value.is_function())
            .ok_or_else(|| error(format!("{name} must be an object, got {}", describe(value))))?;
        for key in Object::keys(object)
            .iter()
            .filter_map(|key| key.as_string())
        {
            if !known.iter().any(|names| names.contains(&key.as_str())) {
                return Err(error(format!("invalid {name}: unknown field `{key}`")));
            }
        }

        Ok(fields)
    }

    /// The field `key`; `None` if it is missing or `undefined`.
    ///
    /// # Errors
    ///
    /// Returns what a getter throws.
    pub fn get(&self, key: &str) -> Result<Option<JsValue>, JsValue> {
        if self.object.is_undefined() {
            return Ok(None);
        }

        Reflect::get(&self.object, &key.into())
            .map(|value| Some(value).filter(|v| !v.is_undefined()))
    }

    /// The field `key`.
    ///
    /// # Errors
    ///
    /// Returns an `Error` if it is missing.
    pub fn require(&self, key: &str) -> Result<JsValue, JsValue> {
        self.get(key)?.ok_or_else(|| self.missing(key))
    }

    /// The error for the missing field `key`.
    #[must_use]
    pub fn missing(&self, key: &str) -> JsValue {
        error(format!("invalid {}: missing field `{key}`", self.name))
    }

    /// Reads the field `key` as a `T`.
    ///
    /// # Errors
    ///
    /// Returns an `Error` if the value does not fit.
    pub fn data<T: DeserializeOwned>(&self, key: &str) -> Result<Option<T>, JsValue> {
        self.get(key)?
            .map(|value| read(&format!("{} {key}", self.name), &value))
            .transpose()
    }

    /// The function in the field `key`.
    ///
    /// # Errors
    ///
    /// Returns an `Error` if there is something else.
    pub fn callback(&self, key: &str, failure: &Failure) -> Result<Option<Callback>, JsValue> {
        self.get(key)?
            .map(|value| Callback::new(key, &value, failure))
            .transpose()
    }

    /// The whole number in the field `key`, at least `min`.
    ///
    /// # Errors
    ///
    /// Returns an `Error` if there is something else.
    pub fn size(&self, key: &str, min: u32) -> Result<Option<usize>, JsValue> {
        self.get(key)?
            .map(|value| {
                whole(&value)
                    .filter(|&size| size >= min)
                    .map(|size| size as usize)
                    .ok_or_else(|| self.wrong(key, &format!("a whole number from {min}"), &value))
            })
            .transpose()
    }

    /// The whole number in the field `key`, at least `min`.
    ///
    /// # Errors
    ///
    /// Returns an `Error` if it is missing or something else.
    pub fn require_size(&self, key: &str, min: u32) -> Result<usize, JsValue> {
        self.size(key, min)?.ok_or_else(|| self.missing(key))
    }

    /// The size of a table in the field `key`, whose memory is allocated up front.
    ///
    /// # Errors
    ///
    /// Returns an `Error` if it is missing or something else.
    pub fn require_capacity(&self, key: &str, min: u32) -> Result<usize, JsValue> {
        /// Fits in the 4 GB of a WebAssembly module.
        const MAX: usize = 1 << 24;

        let size = self.require_size(key, min)?;
        if size > MAX {
            return Err(self.wrong(key, &format!("at most {MAX}"), &JsValue::from(size)));
        }

        Ok(size)
    }

    /// The finite cost in the field `key`.
    ///
    /// # Errors
    ///
    /// Returns an `Error` if there is something else.
    pub fn cost(&self, key: &str) -> Result<Option<NonNegF64>, JsValue> {
        self.get(key)?
            .map(|value| {
                finite_cost(&value).map_err(|_| {
                    self.wrong(key, &format!("a number from 0 to {MAX_COST:e}"), &value)
                })
            })
            .transpose()
    }

    /// The weight in the field `key`, from `min` to `max`.
    ///
    /// # Errors
    ///
    /// Returns an `Error` if there is something else.
    pub fn weight(&self, key: &str, min: f64, max: f64) -> Result<Option<Weight>, JsValue> {
        self.get(key)?
            .map(|value| self.weight_of(key, &value, min, max))
            .transpose()
    }

    /// Reads `value`, which is the field `key` or a part of it, as a weight.
    fn weight_of(&self, key: &str, value: &JsValue, min: f64, max: f64) -> Result<Weight, JsValue> {
        value
            .as_f64()
            .filter(|weight| (min..=max).contains(weight))
            .map(thousandths)
            .ok_or_else(|| self.wrong(key, &format!("a number from {min} to {max}"), value))
    }

    /// The array of weights in the field `key`, each from `min` to [`MAX_WEIGHT`].
    ///
    /// # Errors
    ///
    /// Returns an `Error` if it is missing or something else.
    pub fn require_weights(&self, key: &str, min: f64) -> Result<Vec<Weight>, JsValue> {
        let value = self.require(key)?;

        value
            .dyn_ref::<Array>()
            .ok_or_else(|| self.wrong(key, "an array of numbers", &value))?
            .iter()
            .map(|weight| self.weight_of(key, &weight, min, MAX_WEIGHT))
            .collect()
    }

    /// The weight in the field `key`, from `min` to [`MAX_WEIGHT`].
    ///
    /// # Errors
    ///
    /// Returns an `Error` if it is missing or something else.
    pub fn require_weight(&self, key: &str, min: f64) -> Result<Weight, JsValue> {
        self.weight(key, min, MAX_WEIGHT)?
            .ok_or_else(|| self.missing(key))
    }

    /// The limit in the fields [`LIMITS`]. The time starts now.
    ///
    /// # Errors
    ///
    /// Returns an `Error` if a limit is not a number from 0, or the expansions are not whole.
    pub fn limit(&self, failure: &Failure) -> Result<Limit, JsValue> {
        let max_expansions = self
            .get(LIMITS[0])?
            .map(|value| {
                count(&value).ok_or_else(|| self.wrong(LIMITS[0], "a whole number from 0", &value))
            })
            .transpose()?;
        let timeout_ms = self.cost(LIMITS[1])?.map(NonNegF64::get);

        Ok(Limit::new(max_expansions, timeout_ms, failure))
    }

    /// The error for a field that is not what was `expected`.
    fn wrong(&self, key: &str, expected: &str, value: &JsValue) -> JsValue {
        error(format!(
            "invalid {}: {key} must be {expected}, got {}",
            self.name,
            describe(value)
        ))
    }
}

/// Reads the argument `weight`, from 1 to [`MAX_WEIGHT`].
///
/// # Errors
///
/// Returns an `Error` if it is something else.
pub fn weight_from_one(value: &JsValue) -> Result<Weight, JsValue> {
    value
        .as_f64()
        .filter(|weight| (1.0..=MAX_WEIGHT).contains(weight))
        .map(thousandths)
        .ok_or_else(|| {
            error(format!(
                "weight must be a number from 1 to {MAX_WEIGHT}, got {}",
                describe(value)
            ))
        })
}

/// The largest weight. Together with thousandths it fits the integers of [`Weight`].
pub const MAX_WEIGHT: f64 = 1_000_000.0;

/// `weight` in thousandths, rounded down so that a bound asked for holds. A weight with three
/// decimals stays exact although `1.001 * 1000` is below 1001 as a float.
fn thousandths(weight: f64) -> Weight {
    let nearest = (weight * 1000.0).round();
    let down = if nearest / 1000.0 > weight {
        nearest - 1.0
    } else {
        nearest
    };

    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "a whole number from 0 to 1000 * MAX_WEIGHT"
    )]
    Weight::new(down as u32, 1000)
}

/// A number that is a `u32`.
#[must_use]
pub fn whole(value: &JsValue) -> Option<u32> {
    count(value).and_then(|number| u32::try_from(number).ok())
}

/// A whole number from 0 that a JavaScript number holds exactly.
fn count(value: &JsValue) -> Option<u64> {
    /// `Number.MAX_SAFE_INTEGER`.
    const MAX: f64 = 9_007_199_254_740_991.0;

    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "a whole number from 0 to MAX"
    )]
    value
        .as_f64()
        .filter(|number| (0.0..=MAX).contains(number) && number.fract() == 0.0)
        .map(|number| number as u64)
}

#[cfg(test)]
mod tests {
    //! Tests for the rounding of weights.

    use super::thousandths;

    /// Three decimals stay exact, more are rounded down.
    #[test]
    fn weights_round_down() {
        for (weight, expected) in [
            (1.0, 1000),
            (1.001, 1001),
            (1.1, 1100),
            (1.0006, 1000),
            (0.0, 0),
        ] {
            assert_eq!(thousandths(weight).numerator(), expected, "{weight}");
        }
    }
}
