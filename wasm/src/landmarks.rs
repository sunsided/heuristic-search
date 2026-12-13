//! Lower bounds from landmarks: the classes `Landmarks` and `LandmarkHeuristic`.

use std::rc::Rc;

use heuristic_search::{self as hs, LandmarkSelection, NonNegF64};
use serde::Deserialize;
use serde_json::Value;
use wasm_bindgen::prelude::*;

use crate::bridge::write;
use crate::callback::Failure;
use crate::fields::Fields;
use crate::graph::AnyGraph;
use crate::state::{Cost, State};

/// [`LandmarkSelection`] for serde.
#[derive(Debug, Clone, Copy, Default, Deserialize)]
#[serde(rename_all = "camelCase")]
enum SelectionOption {
    /// [`LandmarkSelection::Farthest`].
    #[default]
    Farthest,
    /// [`LandmarkSelection::Avoidance`].
    Avoidance,
}

impl From<SelectionOption> for LandmarkSelection {
    fn from(option: SelectionOption) -> Self {
        match option {
            SelectionOption::Farthest => Self::Farthest,
            SelectionOption::Avoidance => Self::Avoidance,
        }
    }
}

/// See [`heuristic_search::Landmarks`].
#[wasm_bindgen]
pub struct Landmarks {
    /// The tables.
    tables: Rc<hs::Landmarks<State, Cost>>,
}

#[wasm_bindgen]
impl Landmarks {
    /// Builds the tables for `{ graph, start, count, selection }`.
    ///
    /// # Errors
    ///
    /// Returns an `Error` if a field does not fit, or the error of a callback.
    #[wasm_bindgen(constructor)]
    pub fn new(settings: &JsValue) -> Result<Self, JsValue> {
        let failure = Failure::default();
        let known = ["graph", "start", "count", "selection"];
        let fields = Fields::new("settings", settings, &[&known])?;
        let graph = AnyGraph::read(&fields.require("graph")?, &failure)?;
        graph.need_predecessors()?;
        let start = graph.state("start", &fields.require("start")?)?;
        let count = fields.require_size("count", 0)?;
        let selection: SelectionOption = fields.data("selection")?.unwrap_or_default();

        let tables = hs::Landmarks::build(&graph, start, count, selection.into());
        failure.check()?;

        Ok(Self {
            tables: Rc::new(tables),
        })
    }

    /// The landmark states, in the order they were picked.
    ///
    /// # Errors
    ///
    /// Never.
    #[wasm_bindgen(getter)]
    pub fn landmarks(&self) -> Result<JsValue, JsValue> {
        let states: Value = self.tables.landmarks().map(State::to_value).collect();

        write(&states)
    }

    /// See [`heuristic_search::Landmarks::lower_bound`]; infinite if there is no path.
    ///
    /// # Errors
    ///
    /// Returns an `Error` if an argument is no state.
    #[wasm_bindgen(js_name = lowerBound)]
    pub fn lower_bound(&self, from: &JsValue, to: &JsValue) -> Result<f64, JsValue> {
        let bound = self
            .tables
            .lower_bound(&State::read("from", from)?, &State::read("to", to)?);

        Ok(bound.map_or(f64::INFINITY, NonNegF64::get))
    }

    /// See [`heuristic_search::Landmarks::heuristic_to`].
    ///
    /// # Errors
    ///
    /// Returns an `Error` if `target` is no state.
    #[wasm_bindgen(js_name = heuristicTo)]
    pub fn heuristic_to(&self, target: &JsValue) -> Result<LandmarkHeuristic, JsValue> {
        State::read("target", target).map(|target| self.heuristic(target, true))
    }

    /// See [`heuristic_search::Landmarks::heuristic_from`].
    ///
    /// # Errors
    ///
    /// Returns an `Error` if `source` is no state.
    #[wasm_bindgen(js_name = heuristicFrom)]
    pub fn heuristic_from(&self, source: &JsValue) -> Result<LandmarkHeuristic, JsValue> {
        State::read("source", source).map(|source| self.heuristic(source, false))
    }
}

impl Landmarks {
    /// The heuristic towards or away from `endpoint`.
    fn heuristic(&self, endpoint: State, toward: bool) -> LandmarkHeuristic {
        LandmarkHeuristic {
            tables: Rc::clone(&self.tables),
            endpoint,
            toward,
        }
    }
}

/// See [`heuristic_search::LandmarkHeuristic`]. Shares the tables with its [`Landmarks`].
#[wasm_bindgen]
#[derive(Debug, Clone)]
pub struct LandmarkHeuristic {
    /// The tables.
    tables: Rc<hs::Landmarks<State, Cost>>,
    /// The fixed end of the paths.
    endpoint: State,
    /// Whether the paths lead to the endpoint instead of away from it.
    toward: bool,
}

#[wasm_bindgen]
impl LandmarkHeuristic {
    /// The lower bound for `state`; infinite if there is no path.
    ///
    /// # Errors
    ///
    /// Returns an `Error` if `state` is no state.
    pub fn estimate(&self, state: &JsValue) -> Result<f64, JsValue> {
        let bound = self.bound(&State::read("state", state)?);

        Ok(bound.map_or(f64::INFINITY, NonNegF64::get))
    }

    /// Another object with the same tables.
    #[must_use]
    pub fn copy(&self) -> Self {
        self.clone()
    }
}

impl LandmarkHeuristic {
    /// The lower bound for `state`; `None` if there is no path.
    #[must_use]
    pub fn bound(&self, state: &State) -> Option<Cost> {
        if self.toward {
            self.tables.lower_bound(state, &self.endpoint)
        } else {
            self.tables.lower_bound(&self.endpoint, state)
        }
    }
}
