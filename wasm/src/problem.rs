//! What to search for: [`Problem`].

use std::collections::HashSet;

use heuristic_search::Goal;
use wasm_bindgen::JsValue;

use crate::bridge::error;
use crate::callback::{Callback, Failure};
use crate::fields::Fields;
use crate::graph::AnyGraph;
use crate::heuristic::Estimate;
use crate::state::State;

/// The fields of a problem.
const FIELDS: [&str; 8] = [
    "graph",
    "start",
    "starts",
    "goal",
    "goals",
    "isGoal",
    "heuristic",
    "backwardHeuristic",
];

/// The states a search looks for.
#[derive(Debug, Clone)]
pub enum Goals {
    /// Explicit states, as a list and as a set.
    States(Vec<State>, HashSet<State>),
    /// Every state a JavaScript function accepts.
    Test(Callback),
}

impl Goals {
    /// The goals `states`.
    #[must_use]
    pub fn new(states: Vec<State>) -> Self {
        let set = states.iter().cloned().collect();

        Self::States(states, set)
    }

    /// The explicit states.
    ///
    /// # Errors
    ///
    /// Returns an `Error` if there is only a function.
    pub fn states(&self) -> Result<Vec<State>, JsValue> {
        match self {
            Self::States(states, _) => Ok(states.clone()),
            Self::Test(_) => Err(error(
                "invalid problem: this needs the field goal or goals, not isGoal",
            )),
        }
    }
}

impl Goal<State> for Goals {
    fn is_goal(&self, state: &State) -> bool {
        match self {
            Self::States(_, set) => set.contains(state),
            Self::Test(function) => function.test(&[state.to_js()]),
        }
    }
}

/// A checked problem.
#[derive(Debug, Clone)]
pub struct Problem {
    /// The graph.
    pub graph: AnyGraph,
    /// The states to start from, with path cost zero.
    pub starts: Vec<State>,
    /// The states to reach.
    pub goals: Goals,
    /// Estimates the cost to the nearest goal.
    pub heuristic: Estimate,
    /// Estimates the cost from the nearest start.
    pub backward: Estimate,
    /// Decides whether a state of the forward side meets a node of the backward side, instead
    /// of equality.
    pub meets: Option<Callback>,
}

impl Problem {
    /// Reads a problem for a search from the starts.
    ///
    /// # Errors
    ///
    /// Returns an `Error` that names the field if something is missing or does not fit.
    pub fn read(value: &JsValue, failure: &Failure) -> Result<Self, JsValue> {
        Self::from_fields(&Fields::new("problem", value, &[&FIELDS])?, failure)
    }

    /// Reads a problem for a search from both ends.
    ///
    /// # Errors
    ///
    /// As for [`Problem::read`], and if the graph has no predecessors.
    pub fn read_bidirectional(value: &JsValue, failure: &Failure) -> Result<Self, JsValue> {
        let fields = Fields::new("problem", value, &[&FIELDS, &["meets"]])?;
        let problem = Self {
            meets: fields.callback("meets", failure)?,
            ..Self::from_fields(&fields, failure)?
        };
        problem.graph.need_predecessors()?;

        Ok(problem)
    }

    /// Reads the fields that every problem has.
    fn from_fields(fields: &Fields, failure: &Failure) -> Result<Self, JsValue> {
        let graph = AnyGraph::read(&fields.require("graph")?, failure)?;
        let starts = ends(fields, &graph, "start", "starts")?
            .ok_or_else(|| error("invalid problem: missing field `start` or `starts`"))?;
        let goals = read_goals(fields, &graph, failure)?
            .ok_or_else(|| error("invalid problem: missing field `goal`, `goals` or `isGoal`"))?;
        let heuristic = read_heuristic(fields, &graph, &goals, failure)?;
        let backward = match fields.get("backwardHeuristic")? {
            Some(value) => Estimate::read("backwardHeuristic", &value, failure)?,
            None => Estimate::default_for(&graph, &starts),
        };

        Ok(Self {
            graph,
            starts,
            goals,
            heuristic,
            backward,
            meets: None,
        })
    }
}

/// Reads `heuristic`, or takes the default for `goals`.
fn read_heuristic(
    fields: &Fields,
    graph: &AnyGraph,
    goals: &Goals,
    failure: &Failure,
) -> Result<Estimate, JsValue> {
    match (fields.get("heuristic")?, goals) {
        (Some(value), _) => Estimate::read("heuristic", &value, failure),
        (None, Goals::States(states, _)) => Ok(Estimate::default_for(graph, states)),
        (None, Goals::Test(_)) => Ok(Estimate::Zero),
    }
}

/// Reads a heuristic and what its default needs: `{ graph, goal, goals, heuristic }`, all
/// optional.
///
/// # Errors
///
/// Returns an `Error` if a field does not fit.
pub fn read_base(value: &JsValue, failure: &Failure) -> Result<Estimate, JsValue> {
    let fields = Fields::new("base", value, &[&["graph", "goal", "goals", "heuristic"]])?;
    if let Some(value) = fields.get("heuristic")? {
        return Estimate::read("heuristic", &value, failure);
    }
    let Some(graph) = fields.get("graph")? else {
        return Ok(Estimate::Zero);
    };

    let graph = AnyGraph::read(&graph, failure)?;
    let goals = ends(&fields, &graph, "goal", "goals")?.unwrap_or_default();

    Ok(Estimate::default_for(&graph, &goals))
}

/// Reads one state from the field `one` or several from the field `many`.
///
/// # Errors
///
/// Returns an `Error` if both are there or a state does not fit.
pub fn ends(
    fields: &Fields,
    graph: &AnyGraph,
    one: &str,
    many: &str,
) -> Result<Option<Vec<State>>, JsValue> {
    match (fields.get(one)?, fields.get(many)?) {
        (Some(_), Some(_)) => Err(error(format!("use either {one} or {many}, not both"))),
        (Some(state), None) => Ok(Some(vec![graph.state(one, &state)?])),
        (None, Some(states)) => graph.states(many, &states).map(Some),
        (None, None) => Ok(None),
    }
}

/// Reads `goal`, `goals` or `isGoal`.
fn read_goals(
    fields: &Fields,
    graph: &AnyGraph,
    failure: &Failure,
) -> Result<Option<Goals>, JsValue> {
    let states = ends(fields, graph, "goal", "goals")?;
    match (states, fields.callback("isGoal", failure)?) {
        (Some(_), Some(_)) => Err(error("use either goal, goals or isGoal, not several")),
        (Some(states), None) => Ok(Some(Goals::new(states))),
        (None, test) => Ok(test.map(Goals::Test)),
    }
}
