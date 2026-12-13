//! The JSON forms of the results.

use heuristic_search::{
    AnytimeResult, GridCell, GridStep, NonNegF64, Octile, Outcome, SearchResult, Solution, Stats,
    TrialResult,
};
use serde_json::{Value, json};

use crate::graph::{Grid, octile_cost};
use crate::state::{Action, Cost, State};

/// What a search on an [`AnyGraph`](crate::graph::AnyGraph) returns.
pub type AnyResult = SearchResult<State, Action, Cost>;

/// The counters of a search.
#[must_use]
pub fn stats(stats: Stats) -> Value {
    json!({
        "expanded": stats.expanded,
        "generated": stats.generated,
        "reopened": stats.reopened,
        "evaluations": stats.evaluations,
    })
}

/// A state or an action of a solution.
pub trait Part {
    /// Whether solutions show it.
    const SHOWN: bool = true;

    /// The JSON form.
    fn part(&self) -> Value;
}

impl Part for State {
    fn part(&self) -> Value {
        self.to_value()
    }
}

impl Part for Action {
    fn part(&self) -> Value {
        self.to_value()
    }
}

/// The action of the searches that do not label edges.
impl Part for () {
    const SHOWN: bool = false;

    fn part(&self) -> Value {
        Value::Null
    }
}

/// A point between cells.
impl Part for (f64, f64) {
    fn part(&self) -> Value {
        json!(self)
    }
}

/// A path with its cost. Without labels it has no `actions`.
#[must_use]
pub fn solution<S: Part, A: Part>(solution: &Solution<S, A, NonNegF64>) -> Value {
    let mut output = json!({
        "states": solution.states.iter().map(Part::part).collect::<Value>(),
        "cost": solution.cost.get(),
    });
    if A::SHOWN {
        output["actions"] = solution.actions.iter().map(Part::part).collect();
    }

    output
}

/// How a search ended, with the path only if there is one.
fn outcome<S: Part, A: Part>(outcome: &Outcome<S, A, NonNegF64>, counters: Stats) -> Value {
    let status = match outcome {
        Outcome::Found(_) => "found",
        Outcome::Unsolvable => "unsolvable",
        Outcome::LimitReached => "limitReached",
        Outcome::Cutoff => "cutoff",
    };
    let mut output = json!({ "status": status, "stats": stats(counters) });
    if let Outcome::Found(path) = outcome {
        output["solution"] = solution(path);
    }

    output
}

/// The result of a search.
#[must_use]
pub fn search<S: Part, A: Part>(result: &SearchResult<S, A, NonNegF64>) -> Value {
    outcome(&result.outcome, result.stats)
}

/// The result of an anytime search.
#[must_use]
pub fn anytime(result: &AnytimeResult<State, Action, Cost>) -> Value {
    let mut output = json!({ "complete": result.complete, "stats": stats(result.stats) });
    if let Some(path) = &result.solution {
        output["solution"] = solution(path);
    }

    output
}

/// The result of one trial of a real-time search.
#[must_use]
pub fn trial<A: Part>(result: &TrialResult<State, A, Cost>) -> Value {
    let mut output = outcome(&result.outcome, result.stats);
    output["trial"] = json!({
        "moves": result.trial.moves,
        "steps": result.trial.steps,
        "updates": result.trial.updates,
        "maxStepExpansions": result.trial.max_step_expansions,
        "maxStepUpdates": result.trial.max_step_updates,
    });

    output
}

/// Turns the cells and the exact costs of a result on `grid` into ids and numbers.
#[must_use]
pub fn octile(grid: &Grid, result: SearchResult<GridCell, GridStep, Octile>) -> AnyResult {
    convert(result, |cell| grid.state(cell), Action::Step, octile_cost)
}

/// Turns the cells of an any-angle result on `grid` into ids.
#[must_use]
pub fn any_angle(
    grid: &Grid,
    result: SearchResult<GridCell, (), Cost>,
) -> SearchResult<State, (), Cost> {
    convert(result, |cell| grid.state(cell), |()| (), |cost| cost)
}

/// Converts every part of a result.
fn convert<S, A, C, S2, A2, C2>(
    result: SearchResult<S, A, C>,
    state: impl Fn(S) -> S2,
    action: impl Fn(A) -> A2,
    cost: impl Fn(C) -> C2,
) -> SearchResult<S2, A2, C2> {
    let outcome = match result.outcome {
        Outcome::Found(path) => Outcome::Found(Solution {
            states: path.states.into_iter().map(state).collect(),
            actions: path.actions.into_iter().map(action).collect(),
            cost: cost(path.cost),
        }),
        Outcome::Unsolvable => Outcome::Unsolvable,
        Outcome::LimitReached => Outcome::LimitReached,
        Outcome::Cutoff => Outcome::Cutoff,
    };

    SearchResult {
        outcome,
        stats: result.stats,
    }
}
