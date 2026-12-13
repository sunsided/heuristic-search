//! Many exact queries on one graph: the class `ContractionHierarchy`.

use heuristic_search::{self as hs, WitnessLimits};
use serde_json::{Value, json};
use wasm_bindgen::prelude::*;

use crate::bridge::{error, write};
use crate::callback::Failure;
use crate::fields::Fields;
use crate::graph::AnyGraph;
use crate::output;
use crate::state::{Action, Cost, State};

/// See [`heuristic_search::ContractionHierarchy`].
#[wasm_bindgen]
pub struct ContractionHierarchy {
    /// The hierarchy, which has a copy of the graph.
    hierarchy: hs::ContractionHierarchy<State, Action, Cost>,
}

#[wasm_bindgen]
impl ContractionHierarchy {
    /// Builds the hierarchy for `{ graph, states, maxHops, maxSettled }`.
    ///
    /// # Errors
    ///
    /// Returns an `Error` if a field does not fit, or the error of a callback.
    #[wasm_bindgen(constructor)]
    pub fn new(settings: &JsValue) -> Result<Self, JsValue> {
        let failure = Failure::default();
        let known = ["graph", "states", "maxHops", "maxSettled"];
        let fields = Fields::new("settings", settings, &[&known])?;
        let graph = AnyGraph::read(&fields.require("graph")?, &failure)?;
        let states = seeds(&fields, &graph)?;
        let default = WitnessLimits::DEFAULT;
        let limits = WitnessLimits {
            max_hops: fields
                .size("maxHops", 0)?
                .and_then(|hops| u32::try_from(hops).ok())
                .unwrap_or(default.max_hops),
            max_settled: fields.size("maxSettled", 0)?.unwrap_or(default.max_settled),
        };

        let hierarchy = hs::ContractionHierarchy::build_with_limits(&graph, states, limits);
        failure.check()?;

        Ok(Self { hierarchy })
    }

    /// The cheapest path for `{ start, starts, goal, goals }`.
    ///
    /// # Errors
    ///
    /// Returns an `Error` if a field does not fit.
    pub fn query(&self, query: &JsValue) -> Result<JsValue, JsValue> {
        let fields = Fields::new("query", query, &[&["start", "starts", "goal", "goals"]])?;
        let starts = self.ends(&fields, "start", "starts")?;
        let goals = self.ends(&fields, "goal", "goals")?;

        write(&output::search(&self.hierarchy.query_multi(starts, goals)))
    }

    /// The number of states.
    #[wasm_bindgen(getter)]
    #[must_use]
    pub fn size(&self) -> usize {
        self.hierarchy.len()
    }

    /// The number of shortcuts that were added.
    #[wasm_bindgen(getter, js_name = shortcutCount)]
    #[must_use]
    pub fn shortcut_count(&self) -> usize {
        self.hierarchy.shortcut_count()
    }

    /// The position of `state` in the order of importance, if it is in the hierarchy.
    ///
    /// # Errors
    ///
    /// Returns an `Error` if `state` is no state.
    pub fn rank(&self, state: &JsValue) -> Result<Option<usize>, JsValue> {
        Ok(self.hierarchy.rank(&State::read("state", state)?))
    }

    /// See [`heuristic_search::ContractionHierarchy::forward_search_space`].
    ///
    /// # Errors
    ///
    /// Returns an `Error` if `state` is no state.
    #[wasm_bindgen(js_name = forwardSearchSpace)]
    pub fn forward_search_space(&self, state: &JsValue) -> Result<JsValue, JsValue> {
        let state = State::read("state", state)?;

        write(&space(&self.hierarchy.forward_search_space(&state)))
    }

    /// See [`heuristic_search::ContractionHierarchy::backward_search_space`].
    ///
    /// # Errors
    ///
    /// Returns an `Error` if `state` is no state.
    #[wasm_bindgen(js_name = backwardSearchSpace)]
    pub fn backward_search_space(&self, state: &JsValue) -> Result<JsValue, JsValue> {
        let state = State::read("state", state)?;

        write(&space(&self.hierarchy.backward_search_space(&state)))
    }

    /// Reads one or several states, which must be in the hierarchy: the crate ignores others.
    fn ends(&self, fields: &Fields, one: &str, many: &str) -> Result<Vec<State>, JsValue> {
        let read = |value: &JsValue| {
            let state = State::read(one, value)?;
            if self.hierarchy.rank(&state).is_none() {
                return Err(error(format!(
                    "invalid {one}: {} is not in the hierarchy",
                    state.to_value()
                )));
            }

            Ok(state)
        };

        match (fields.get(one)?, fields.get(many)?) {
            (Some(state), None) => Ok(vec![read(&state)?]),
            (None, Some(states)) => states
                .dyn_ref::<js_sys::Array>()
                .ok_or_else(|| error(format!("{many} must be an array")))?
                .iter()
                .map(|state| read(&state))
                .collect(),
            _ => Err(error(format!("use either {one} or {many}"))),
        }
    }
}

/// States with their costs, for [`output`] and the golden cases.
#[must_use]
pub fn space(states: &[(&State, Cost)]) -> Value {
    states
        .iter()
        .map(|(state, cost)| json!({ "state": state.to_value(), "cost": cost.get() }))
        .collect()
}

/// The states to explore a graph from: every vertex of a graph that is data, else the field
/// `states`.
///
/// # Errors
///
/// Returns an `Error` if the field is missing or superfluous.
pub fn seeds(fields: &Fields, graph: &AnyGraph) -> Result<Vec<State>, JsValue> {
    match (graph.vertex_count(), fields.get("states")?) {
        (Some(count), None) => Ok((0..count).map(State::Id).collect()),
        (None, Some(states)) => graph.states("states", &states),
        (Some(_), Some(_)) => Err(error("only a graph of type implicit needs states")),
        (None, None) => Err(error(
            "a graph of type implicit needs states, from which all others can be reached",
        )),
    }
}
