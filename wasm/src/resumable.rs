//! The search that stops and continues: the class `AStarSearch`.

use heuristic_search::{self as hs, Weight};
use serde::Deserialize;
use wasm_bindgen::prelude::*;

use crate::bridge::{error, write};
use crate::callback::Failure;
use crate::fields::{Fields, LIMITS};
use crate::graph::AnyGraph;
use crate::heuristic::Estimate;
use crate::output;
use crate::problem::{Goals, Problem};
use crate::state::{Action, Cost, State};

/// The order in which the search expands states.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "camelCase")]
enum Algorithm {
    /// A*.
    #[default]
    AStar,
    /// Weighted A*.
    WeightedAStar,
    /// Greedy best-first search.
    Gbfs,
    /// Dijkstra's algorithm.
    Dijkstra,
}

/// See [`heuristic_search::AStarSearch`]. Owns its graph and goals.
#[wasm_bindgen]
pub struct AStarSearch {
    /// The graph.
    graph: AnyGraph,
    /// The goals.
    goals: Goals,
    /// The search.
    search: hs::AStarSearch<State, Action, Cost, Estimate>,
    /// Where the errors of callbacks go.
    failure: Failure,
}

#[wasm_bindgen]
impl AStarSearch {
    /// Prepares a search. The options are `algorithm` and `weight`.
    ///
    /// # Errors
    ///
    /// Returns an `Error` for invalid arguments, or the error of a callback.
    #[wasm_bindgen(constructor)]
    pub fn new(problem: &JsValue, options: &JsValue) -> Result<Self, JsValue> {
        let failure = Failure::default();
        let Problem {
            graph,
            starts,
            goals,
            heuristic,
            ..
        } = Problem::read(problem, &failure)?;
        let options = Fields::new("options", options, &[&["algorithm", "weight"]])?;
        let algorithm: Algorithm = options.data("algorithm")?.unwrap_or_default();
        let weight = weight(&options, algorithm)?;

        let search = match algorithm {
            Algorithm::AStar => hs::AStarSearch::new_multi(&graph, starts, &goals, heuristic),
            Algorithm::WeightedAStar => {
                hs::AStarSearch::new_weighted_multi(&graph, starts, &goals, heuristic, weight)
            }
            Algorithm::Gbfs => hs::AStarSearch::new_gbfs_multi(&graph, starts, &goals, heuristic),
            Algorithm::Dijkstra => {
                hs::AStarSearch::new_multi(&graph, starts, &goals, Estimate::Zero)
            }
        };
        failure.check()?;

        Ok(Self {
            graph,
            goals,
            search,
            failure,
        })
    }

    /// Continues the search until it ends or reaches the limits of this call.
    ///
    /// # Errors
    ///
    /// Returns an `Error` for invalid options, or the error of a callback.
    pub fn compute(&mut self, options: &JsValue) -> Result<JsValue, JsValue> {
        self.failure.check()?;
        let limit = Fields::new("options", options, &[&LIMITS])?.limit(&self.failure)?;
        let result = self.search.compute(&self.graph, &self.goals, limit);
        self.failure.check()?;

        write(&output::search(&result))
    }

    /// The counters of every call so far.
    ///
    /// # Errors
    ///
    /// Never.
    #[wasm_bindgen(getter)]
    pub fn stats(&self) -> Result<JsValue, JsValue> {
        write(&output::stats(self.search.stats()))
    }
}

/// Reads the weight, which Weighted A* needs and the other algorithms do not have.
fn weight(options: &Fields, algorithm: Algorithm) -> Result<Weight, JsValue> {
    if algorithm == Algorithm::WeightedAStar {
        return options.require_weight("weight", 0.0);
    }
    if options.get("weight")?.is_some() {
        return Err(error("only the algorithm weightedAStar has a weight"));
    }

    Ok(Weight::ONE)
}
