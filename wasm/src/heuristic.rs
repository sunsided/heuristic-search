//! The heuristics JavaScript can pass ([`Estimate`], [`Distance`]).

use std::rc::Rc;

use heuristic_search::{GridCell, Heuristic, Octile};
use wasm_bindgen::convert::TryFromJsValue;
use wasm_bindgen::{JsCast, JsValue};

use crate::bridge::error;
use crate::callback::{Callback, Failure};
use crate::graph::{AnyGraph, octile_cost};
use crate::landmarks::LandmarkHeuristic;
use crate::learned::LearnedHeuristic;
use crate::state::{Cost, State};

/// A heuristic of any kind. Clones share its data.
#[derive(Debug, Clone, Default)]
pub enum Estimate {
    /// Zero everywhere.
    #[default]
    Zero,
    /// The octile distance on a grid of this width to the nearest of some cells.
    Octile(usize, Rc<[GridCell]>),
    /// Lower bounds from landmarks.
    Landmarks(LandmarkHeuristic),
    /// The values that real-time searches have learned.
    Learned(LearnedHeuristic),
    /// A JavaScript function.
    Function(Callback),
}

impl Estimate {
    /// Reads a heuristic. `name` says what it is for the error message.
    ///
    /// # Errors
    ///
    /// Returns an `Error` if `value` is no heuristic.
    pub fn read(name: &str, value: &JsValue, failure: &Failure) -> Result<Self, JsValue> {
        if value.is_function() {
            return Callback::new(name, value, failure).map(Self::Function);
        }

        shared::<LandmarkHeuristic>(value)
            .map(Self::Landmarks)
            .or_else(|| shared::<LearnedHeuristic>(value).map(Self::Learned))
            .ok_or_else(|| {
                error(format!(
                    "{name} must be a function, a LandmarkHeuristic or a LearnedHeuristic"
                ))
            })
    }

    /// The default: the octile distance to the nearest of `ends` on a grid, else zero.
    #[must_use]
    pub fn default_for(graph: &AnyGraph, ends: &[State]) -> Self {
        let AnyGraph::Grid(grid) = graph else {
            return Self::Zero;
        };

        let cells: Rc<[GridCell]> = ends
            .iter()
            .filter_map(|state| match state {
                State::Id(id) => Some(grid.cell(*id)),
                State::Json(_) => None,
            })
            .collect();
        if cells.is_empty() {
            return Self::Zero;
        }

        Self::Octile(heuristic_search::UniformGrid::width(grid), cells)
    }
}

/// The Rust value behind a JavaScript object of class `T`, which stays usable: its method
/// `copy` gives an object that can be taken apart.
fn shared<T: TryFromJsValue>(value: &JsValue) -> Option<T> {
    let copy = js_sys::Reflect::get(value, &"copy".into())
        .ok()?
        .dyn_into::<js_sys::Function>()
        .ok()?
        .call0(value)
        .ok()?;

    T::try_from_js_value(copy).ok()
}

impl Heuristic<State, Cost> for Estimate {
    fn estimate(&mut self, state: &State) -> Option<Cost> {
        match self {
            Self::Zero => Some(Cost::default()),
            Self::Octile(width, ends) => {
                let State::Id(id) = state else {
                    return Some(Cost::default());
                };
                let id = *id as usize;
                let cell = (id % *width, id / *width);

                ends.iter()
                    .map(|end| octile_cost(Octile::between(cell, *end)))
                    .min()
            }
            Self::Landmarks(landmarks) => landmarks.bound(state),
            Self::Learned(table) => table.value(state),
            Self::Function(function) => function.cost(&[state.to_js()]),
        }
    }
}

/// An estimate of the cost between two states.
pub type Distance = Box<dyn Fn(&State, &State) -> Cost>;

/// Wraps the function `distance(from, to)`; without one, the octile distance on a grid, else
/// zero.
pub fn distance(graph: &AnyGraph, function: Option<Callback>) -> Distance {
    if let Some(function) = function {
        return Box::new(move |from, to| function.finite_cost(&[from.to_js(), to.to_js()]));
    }

    let AnyGraph::Grid(grid) = graph else {
        return Box::new(|_, _| Cost::default());
    };

    let width = heuristic_search::UniformGrid::width(grid);
    Box::new(move |from, to| match (from, to) {
        (State::Id(from), State::Id(to)) => {
            let cell = |id: u32| (id as usize % width, id as usize / width);

            octile_cost(Octile::between(cell(*from), cell(*to)))
        }
        _ => Cost::default(),
    })
}
