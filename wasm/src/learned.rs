//! The values that real-time searches learn: the class `LearnedHeuristic`.

use std::cell::{RefCell, RefMut};
use std::rc::Rc;

use heuristic_search::{self as hs, Heuristic, NonNegF64};
use wasm_bindgen::prelude::*;

use crate::bridge::error;
use crate::callback::{Failure, cost};
use crate::heuristic::Estimate;
use crate::problem::read_base;
use crate::state::{Cost, State};

/// The table of the Rust crate.
pub type Table = hs::LearnedHeuristic<State, Cost, Estimate>;

/// See [`heuristic_search::LearnedHeuristic`]. Copies share the table.
#[wasm_bindgen]
#[derive(Debug, Clone)]
pub struct LearnedHeuristic {
    /// The learned values and the heuristic for all other states.
    table: Rc<RefCell<Table>>,
    /// The error of a callback that cut off learning, after which the values mean nothing.
    failure: Failure,
}

#[wasm_bindgen]
impl LearnedHeuristic {
    /// An empty table over the heuristic of `{ graph, goal, goals, heuristic }`.
    ///
    /// # Errors
    ///
    /// Returns an `Error` if a field does not fit.
    #[wasm_bindgen(constructor)]
    pub fn new(base: &JsValue) -> Result<Self, JsValue> {
        let failure = Failure::default();
        let base = read_base(base, &failure)?;

        Ok(Self {
            table: Rc::new(RefCell::new(hs::LearnedHeuristic::new(base))),
            failure,
        })
    }

    /// The value of `state`, learned or from the base heuristic; infinite for a dead end.
    ///
    /// # Errors
    ///
    /// Returns an `Error` if `state` is no state, or the error of a callback.
    pub fn get(&self, state: &JsValue) -> Result<f64, JsValue> {
        let state = State::read("state", state)?;
        let value = self.borrow()?.get(&state);
        self.failure.check()?;

        Ok(number(value))
    }

    /// Sets the learned value of `state`; infinity marks a dead end. Returns `true` if the
    /// value changed.
    ///
    /// # Errors
    ///
    /// Returns an `Error` if an argument does not fit, or the error of a callback.
    pub fn set(&self, state: &JsValue, value: &JsValue) -> Result<bool, JsValue> {
        let state = State::read("state", state)?;
        let value = cost(value).map_err(|message| error(format!("invalid value: {message}")))?;
        let changed = self
            .borrow()?
            .set(state, Some(value).filter(|value| value.get().is_finite()));
        self.failure.check()?;

        Ok(changed)
    }

    /// The learned value of `state`, if there is one; infinite for a dead end.
    ///
    /// # Errors
    ///
    /// Returns an `Error` if `state` is no state.
    pub fn learned(&self, state: &JsValue) -> Result<Option<f64>, JsValue> {
        let state = State::read("state", state)?;

        Ok(self.borrow()?.learned(&state).map(number))
    }

    /// The number of states with a learned value.
    ///
    /// # Errors
    ///
    /// Returns an `Error` while a search uses the table.
    #[wasm_bindgen(getter)]
    pub fn size(&self) -> Result<usize, JsValue> {
        Ok(self.borrow()?.len())
    }

    /// The states with a learned value, as `[state, value]`, numbers first.
    ///
    /// # Errors
    ///
    /// Returns an `Error` while a search uses the table.
    pub fn entries(&self) -> Result<js_sys::Array, JsValue> {
        let table = self.borrow()?;
        let mut entries: Vec<_> = table.iter().collect();
        entries.sort_by(|(a, _), (b, _)| a.sort_key().cmp(&b.sort_key()));

        // Not JSON, which has no infinity.
        Ok(entries
            .into_iter()
            .map(|(state, value)| js_sys::Array::of2(&state.to_js(), &number(value).into()))
            .collect())
    }

    /// Forgets every learned value.
    ///
    /// # Errors
    ///
    /// Returns an `Error` while a search uses the table.
    pub fn clear(&self) -> Result<(), JsValue> {
        self.borrow()?.clear();

        Ok(())
    }

    /// Another object with the same table.
    #[must_use]
    pub fn copy(&self) -> Self {
        self.clone()
    }
}

impl LearnedHeuristic {
    /// The table, unless a search uses it: a callback of that search can call in here.
    ///
    /// # Errors
    ///
    /// Returns an `Error` while a search uses the table, or the error that cut off learning.
    pub fn borrow(&self) -> Result<RefMut<'_, Table>, JsValue> {
        self.failure.check()?;

        self.table
            .try_borrow_mut()
            .map_err(|_| error("a search is using this LearnedHeuristic"))
    }

    /// Where the errors of callbacks go.
    #[must_use]
    pub fn failure(&self) -> &Failure {
        &self.failure
    }

    /// The value of `state` for a search that uses the table as its heuristic; `None` for a
    /// dead end.
    #[must_use]
    pub fn value(&self, state: &State) -> Option<Cost> {
        self.table
            .try_borrow_mut()
            .map_or(Some(Cost::default()), |mut table| table.estimate(state))
    }
}

/// A value as a number; a dead end is infinite.
fn number(value: Option<Cost>) -> f64 {
    value.map_or(f64::INFINITY, NonNegF64::get)
}
