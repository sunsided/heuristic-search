//! The functions that the cases pass, and the heuristics that the bindings default to.

use heuristic_search::{Cost as _, Heuristic, Octile, heuristic_fn};
use heuristic_search_wasm::graph::{AnyGraph, octile_cost};
use heuristic_search_wasm::state::{Cost, State};

use crate::Scene;

/// `value` as a cost.
pub fn cost(value: f64) -> Cost {
    Cost::new(value).expect("not negative")
}

/// The number of a state, which all graphs here have.
pub fn id(state: &State) -> u32 {
    match state {
        State::Id(id) => *id,
        State::Json(_) => unreachable!("the graphs are data"),
    }
}

/// `toGoal`: a step along the road costs at least 1, the ring closes after 12.
fn to_goal(state: &State) -> Cost {
    let ahead = (id(state) + 12 - 8) % 12;

    cost(f64::from(ahead.min(12 - ahead)))
}

/// `fromStart`: as [`to_goal`], from vertex 0.
fn from_start(state: &State) -> Cost {
    cost(f64::from(id(state).min(12 - id(state))))
}

/// The octile distance, which is the default on a grid, or zero.
pub fn distance(graph: &AnyGraph) -> impl Fn(&State, &State) -> Cost + Copy + '_ {
    move |from, to| match graph {
        AnyGraph::Grid(grid) => {
            octile_cost(Octile::between(grid.cell(id(from)), grid.cell(id(to))))
        }
        _ => Cost::ZERO,
    }
}

impl Scene {
    /// The estimate towards the goal.
    pub fn estimate(&self, state: &State) -> Cost {
        match self.heuristic {
            Some(_) => to_goal(state),
            None => distance(&self.graph)(state, &self.goal()),
        }
    }

    /// The heuristic towards the goal.
    pub fn forward(&self) -> impl Heuristic<State, Cost> + '_ {
        heuristic_fn(|state: &State| Some(self.estimate(state)))
    }

    /// The heuristic from the start.
    pub fn backward(&self) -> impl Heuristic<State, Cost> + '_ {
        heuristic_fn(|state: &State| {
            Some(match self.heuristic {
                Some(_) => from_start(state),
                None => distance(&self.graph)(&self.start(), state),
            })
        })
    }
}
