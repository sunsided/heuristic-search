//! The searches from both ends.

use heuristic_search::{self as hs, MeetResult, meet_fn};
use wasm_bindgen::prelude::*;

use crate::bridge::error;
use crate::callback::Failure;
use crate::graph::AnyGraph;
use crate::output::AnyResult;
use crate::problem::Problem;
use crate::search::Run;
use crate::state::State;

/// Reads a bidirectional problem and the limits.
fn read(problem: &JsValue, options: &JsValue) -> Result<(Run, Vec<State>), JsValue> {
    let failure = Failure::default();
    let problem = Problem::read_bidirectional(problem, &failure)?;
    let goals = problem.goals.states()?;

    Run::with(problem, options, &[], failure).map(|run| (run, goals))
}

/// Returns the result of a search with the function `meets`.
fn replayed(run: &Run, result: MeetResult<AnyGraph>) -> Result<AnyResult, JsValue> {
    run.failure.check()?;

    result.map_err(|failed| {
        error(format!(
            "the action {} of the backward search cannot be applied in the state {}",
            failed.action.to_value(),
            failed.state.to_value()
        ))
    })
}

/// Defines the binding of a search from both ends: `$multi` without and `$meet` with the
/// function `meets`. `$heuristic` names the heuristics it takes.
macro_rules! bidirectional {
    ($(#[$doc:meta])* $name:ident, $js:ident, $multi:ident, $meet:ident $(, $heuristic:ident)*) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// Returns an `Error` for invalid arguments, the error of a callback, or an `Error` if
        /// the function `meets` joined two ends that do not fit.
        #[wasm_bindgen(js_name = $js)]
        pub fn $name(problem: &JsValue, options: &JsValue) -> Result<JsValue, JsValue> {
            let (run, goals) = read(problem, options)?;
            let Problem { graph, starts, meets, .. } = &run.problem;
            let result = match meets {
                None => hs::$multi(
                    graph,
                    starts.clone(),
                    goals,
                    $(run.problem.$heuristic.clone(),)*
                    run.limit.clone(),
                ),
                Some(meets) => replayed(&run, hs::$meet(
                    graph,
                    starts.clone(),
                    goals,
                    $(run.problem.$heuristic.clone(),)*
                    meet_fn(|state: &State, node: &State| {
                        meets.test(&[state.to_js(), node.to_js()])
                    }),
                    run.limit.clone(),
                ))?,
            };

            run.finish(&result)
        }
    };
}

bidirectional!(
    /// See [`heuristic_search::bidirectional_bfs`].
    bidirectional_bfs,
    bidirectionalBfs,
    bidirectional_bfs_multi,
    bidirectional_bfs_meet
);
bidirectional!(
    /// See [`heuristic_search::bidirectional_dijkstra`].
    bidirectional_dijkstra,
    bidirectionalDijkstra,
    bidirectional_dijkstra_multi,
    bidirectional_dijkstra_meet
);
bidirectional!(
    /// See [`heuristic_search::nbs`].
    nbs,
    nbs,
    nbs_multi,
    nbs_meet,
    heuristic,
    backward
);
bidirectional!(
    /// See [`heuristic_search::dibbs`].
    dibbs,
    dibbs,
    dibbs_multi,
    dibbs_meet,
    heuristic,
    backward
);
bidirectional!(
    /// See [`heuristic_search::bae_star`].
    bae_star,
    baeStar,
    bae_star_multi,
    bae_star_meet,
    heuristic,
    backward
);
bidirectional!(
    /// See [`heuristic_search::mm`].
    mm,
    mm,
    mm_multi,
    mm_meet,
    heuristic,
    backward
);
