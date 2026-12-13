//! Costs and next steps to a goal for many agents: the class `FlowField`.

use heuristic_search::{self as hs, NonNegF64};
use serde_json::json;
use wasm_bindgen::prelude::*;

use crate::bridge::{error, write};
use crate::callback::Failure;
use crate::fields::{Fields, LIMITS};
use crate::graph::AnyGraph;
use crate::output;
use crate::problem::ends;
use crate::state::{Action, Cost, State};

/// See [`heuristic_search::FlowField`]. Owns its graph.
#[wasm_bindgen]
pub struct FlowField {
    /// The graph.
    graph: AnyGraph,
    /// The field.
    field: hs::FlowField<State, Action, Cost>,
    /// Where the errors of callbacks go.
    failure: Failure,
}

#[wasm_bindgen]
impl FlowField {
    /// Builds the field for `{ graph, goal, goals }`.
    ///
    /// # Errors
    ///
    /// Returns an `Error` for invalid arguments, or the error of a callback.
    #[wasm_bindgen(constructor)]
    pub fn new(problem: &JsValue, options: &JsValue) -> Result<Self, JsValue> {
        let failure = Failure::default();
        let fields = Fields::new("problem", problem, &[&["graph", "goal", "goals"]])?;
        let graph = AnyGraph::read(&fields.require("graph")?, &failure)?;
        graph.need_predecessors()?;
        let goals = goals(&fields, &graph)?;
        let limit = Fields::new("options", options, &[&LIMITS])?.limit(&failure)?;
        let field = hs::FlowField::build(&graph, goals, limit);
        failure.check()?;

        Ok(Self {
            graph,
            field,
            failure,
        })
    }

    /// Replaces the field by one for `{ goal, goals }` on the same graph, or on `graph` if it
    /// is there too.
    ///
    /// # Errors
    ///
    /// Returns an `Error` for invalid arguments, or the error of a callback.
    pub fn rebuild(&mut self, problem: &JsValue, options: &JsValue) -> Result<(), JsValue> {
        self.failure.check()?;
        let fields = Fields::new("problem", problem, &[&["graph", "goal", "goals"]])?;
        let replacement = fields
            .get("graph")?
            .map(|graph| AnyGraph::read(&graph, &self.failure))
            .transpose()?;
        let graph = replacement.as_ref().unwrap_or(&self.graph);
        graph.need_predecessors()?;
        let goals = goals(&fields, graph)?;
        let limit = Fields::new("options", options, &[&LIMITS])?.limit(&self.failure)?;

        self.field.rebuild(graph, goals, limit);
        if let Some(graph) = replacement {
            self.graph = graph;
        }

        self.failure.check()
    }

    /// See [`heuristic_search::FlowField::cost`].
    ///
    /// # Errors
    ///
    /// Returns an `Error` if `state` is not in the graph.
    pub fn cost(&self, state: &JsValue) -> Result<Option<f64>, JsValue> {
        Ok(self.field.cost(&self.state(state)?).map(NonNegF64::get))
    }

    /// See [`heuristic_search::FlowField::next`].
    ///
    /// # Errors
    ///
    /// Returns an `Error` if `state` is not in the graph.
    pub fn next(&self, state: &JsValue) -> Result<JsValue, JsValue> {
        let state = self.state(state)?;
        let Some((action, next, cost)) = self.field.next(&state) else {
            return Ok(JsValue::UNDEFINED);
        };

        write(&json!({
            "action": action.to_value(),
            "state": next.to_value(),
            "cost": cost.get(),
        }))
    }

    /// See [`heuristic_search::FlowField::path`].
    ///
    /// # Errors
    ///
    /// Returns an `Error` if `state` is not in the graph.
    pub fn path(&self, state: &JsValue) -> Result<JsValue, JsValue> {
        match self.field.path(&self.state(state)?) {
            Some(path) => write(&output::solution(&path)),
            None => Ok(JsValue::UNDEFINED),
        }
    }

    /// See [`heuristic_search::FlowField::is_complete`].
    #[wasm_bindgen(getter)]
    #[must_use]
    pub fn complete(&self) -> bool {
        self.field.is_complete()
    }

    /// The counters of the last search.
    ///
    /// # Errors
    ///
    /// Never.
    #[wasm_bindgen(getter)]
    pub fn stats(&self) -> Result<JsValue, JsValue> {
        write(&output::stats(self.field.stats()))
    }

    /// Reads an argument, unless the field was cut off by an error.
    fn state(&self, value: &JsValue) -> Result<State, JsValue> {
        self.failure.check()?;

        self.graph.state("state", value)
    }
}

/// Reads the goals.
fn goals(fields: &Fields, graph: &AnyGraph) -> Result<Vec<State>, JsValue> {
    ends(fields, graph, "goal", "goals")?
        .ok_or_else(|| error("invalid problem: missing field `goal` or `goals`"))
}
