//! The bounded-suboptimal searches with estimates of their own: focal search and EES.

use std::cmp::Ordering;

use heuristic_search::{self as hs, EesEstimates, FocalKey};
use js_sys::{Object, Reflect};
use wasm_bindgen::prelude::*;

use crate::callback::{Callback, describe};
use crate::heuristic::Estimate;
use crate::search::Run;
use crate::state::{Action, Cost, State};

/// A key of the focal list: any number but `NaN`, smaller first.
#[derive(Debug, Clone, Copy)]
pub struct Key(f64);

impl PartialEq for Key {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other).is_eq()
    }
}

impl Eq for Key {}

impl PartialOrd for Key {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Key {
    fn cmp(&self, other: &Self) -> Ordering {
        self.0.total_cmp(&other.0)
    }
}

/// Keys from a JavaScript function `focal(state, parent)`.
struct Focal(Callback);

impl Focal {
    /// Calls the function.
    fn key(&self, state: &State, parent: JsValue) -> Key {
        let key = self.0.call(&[state.to_js(), parent], |value| {
            value
                .as_f64()
                .filter(|key| !key.is_nan())
                // `-0` and `0` are the same key.
                .map(|key| Key(key + 0.0))
                .ok_or_else(|| format!("expected a number, got {}", describe(value)))
        });

        key.unwrap_or(Key(0.0))
    }
}

impl FocalKey<State, Action, Cost> for Focal {
    type Key = Key;

    fn start(&mut self, state: &State) -> Key {
        self.key(state, JsValue::UNDEFINED)
    }

    fn extend(
        &mut self,
        parent_key: &Key,
        parent: &State,
        action: &Action,
        cost: Cost,
        state: &State,
    ) -> Key {
        let object = Object::new();
        for (name, value) in [
            ("key", parent_key.0.into()),
            ("state", parent.to_js()),
            ("action", action.to_js()),
            ("cost", cost.get().into()),
        ] {
            // Setting a field of a new object cannot fail.
            let _ = Reflect::set(&object, &name.into(), &value);
        }

        self.key(state, object.into())
    }
}

/// See [`heuristic_search::focal_search`].
///
/// # Errors
///
/// Returns an `Error` for invalid arguments, or the error of a callback.
#[wasm_bindgen(js_name = focalSearch)]
pub fn focal_search(problem: &JsValue, options: &JsValue) -> Result<JsValue, JsValue> {
    let run = Run::new(problem, options, &["weight", "focal"])?;
    let focal = Callback::new("focal", &run.options.require("focal")?, &run.failure)?;
    let result = hs::focal_search_multi(
        &run.problem.graph,
        run.problem.starts.clone(),
        &run.problem.goals,
        run.problem.heuristic.clone(),
        Focal(focal),
        run.options.require_weight("weight", 1.0)?,
        run.limit.clone(),
    );

    run.finish(&result)
}

/// See [`heuristic_search::ees`].
///
/// # Errors
///
/// Returns an `Error` for invalid arguments, or the error of a callback.
#[wasm_bindgen]
pub fn ees(problem: &JsValue, options: &JsValue) -> Result<JsValue, JsValue> {
    let run = Run::new(problem, options, &["weight", "costToGo", "distanceToGo"])?;
    let estimate = |key| Estimate::read(key, &run.options.require(key)?, &run.failure);
    let estimates = EesEstimates {
        admissible: run.problem.heuristic.clone(),
        cost_to_go: estimate("costToGo")?,
        distance_to_go: estimate("distanceToGo")?,
    };
    let result = hs::ees_multi(
        &run.problem.graph,
        run.problem.starts.clone(),
        &run.problem.goals,
        estimates,
        run.options.require_weight("weight", 1.0)?,
        run.limit.clone(),
    );

    run.finish(&result)
}
