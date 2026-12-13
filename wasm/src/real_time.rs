//! The real-time searches, which learn in a [`LearnedHeuristic`].

use heuristic_search::{self as hs, TrialResult};
use wasm_bindgen::prelude::*;

use crate::bridge::{error, write};
use crate::fields::Fields;
use crate::learned::{LearnedHeuristic, Table};
use crate::output;
use crate::problem::Problem;
use crate::search::Run;
use crate::state::{Action, Cost, State};

/// What a trial returns.
type Trial = TrialResult<State, Action, Cost>;

/// Runs one trial from the start. Errors of callbacks go to the table, whose values
/// mean nothing after one.
fn trial(
    problem: &JsValue,
    table: &LearnedHeuristic,
    options: &JsValue,
    known: &[&str],
    search: impl FnOnce(&Run, State, &mut Table) -> Result<Trial, JsValue>,
) -> Result<JsValue, JsValue> {
    let (problem, start) = read(problem, table)?;
    let run = Run::with(problem, options, known, table.failure().clone())?;
    let result = search(&run, start, &mut *table.borrow()?)?;
    run.failure.check()?;

    write(&output::trial(&result))
}

/// Reads a problem with one start.
fn read(problem: &JsValue, table: &LearnedHeuristic) -> Result<(Problem, State), JsValue> {
    let problem = Problem::read(problem, table.failure())?;
    let [start] = &problem.starts[..] else {
        return Err(error(
            "invalid problem: a real-time search has exactly one start",
        ));
    };
    let start = start.clone();

    Ok((problem, start))
}

/// Reads the option `lookahead`.
fn lookahead(options: &Fields) -> Result<usize, JsValue> {
    options.require_size("lookahead", 1)
}

/// Defines the binding of a real-time search. `$option` reads its one option.
macro_rules! real_time {
    ($(#[$doc:meta])* $name:ident, $js:ident, $search:ident $(, $key:literal, $option:ident)?) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// Returns an `Error` for invalid arguments, or the error of a callback.
        #[wasm_bindgen(js_name = $js)]
        pub fn $name(
            problem: &JsValue,
            table: &LearnedHeuristic,
            options: &JsValue,
        ) -> Result<JsValue, JsValue> {
            trial(problem, table, options, &[$($key)?], |run, start, table| {
                Ok(hs::$search(
                    &run.problem.graph,
                    start,
                    &run.problem.goals,
                    table,
                    $($option(&run.options)?,)?
                    run.limit.clone(),
                ))
            })
        }
    };
}

real_time!(
    /// See [`heuristic_search::lrta_star`].
    lrta_star,
    lrtaStar,
    lrta_star
);
real_time!(
    /// See [`heuristic_search::rta_star`].
    rta_star,
    rtaStar,
    rta_star
);
real_time!(
    /// See [`heuristic_search::lss_lrta_star`].
    lss_lrta_star,
    lssLrtaStar,
    lss_lrta_star,
    "lookahead",
    lookahead
);
real_time!(
    /// See [`heuristic_search::rtaa_star`].
    rtaa_star,
    rtaaStar,
    rtaa_star,
    "lookahead",
    lookahead
);
real_time!(
    /// See [`heuristic_search::lhb_lrta_star`].
    lhb_lrta_star,
    lhbLrtaStar,
    lhb_lrta_star,
    "lookahead",
    lookahead
);
real_time!(
    /// See [`heuristic_search::lhb_gbfs`].
    lhb_gbfs,
    lhbGbfs,
    lhb_gbfs,
    "lookahead",
    lookahead
);

/// See [`heuristic_search::lhb_bwa_star`].
///
/// # Errors
///
/// Returns an `Error` for invalid arguments, or the error of a callback.
#[wasm_bindgen(js_name = lhbBwaStar)]
pub fn lhb_bwa_star(
    problem: &JsValue,
    table: &LearnedHeuristic,
    options: &JsValue,
) -> Result<JsValue, JsValue> {
    let known = ["lookahead", "weight", "batch"];

    trial(problem, table, options, &known, |run, start, table| {
        Ok(hs::lhb_bwa_star(
            &run.problem.graph,
            start,
            &run.problem.goals,
            table,
            lookahead(&run.options)?,
            // The algorithm has no weights below 1. With 0 an agent can circle forever.
            run.options.require_weight("weight", 1.0)?,
            run.options.require_size("batch", 1)?,
            run.limit.clone(),
        ))
    })
}

/// See [`heuristic_search::lhb_update`]. The start of the problem is the sample.
///
/// # Errors
///
/// Returns an `Error` for invalid arguments, or the error of a callback.
#[wasm_bindgen(js_name = lhbUpdate)]
pub fn lhb_update(
    problem: &JsValue,
    table: &LearnedHeuristic,
    options: &JsValue,
) -> Result<f64, JsValue> {
    let (problem, start) = read(problem, table)?;
    let options = Fields::new("options", options, &[&["expansions"]])?;
    let changed = hs::lhb_update(
        &problem.graph,
        start,
        &problem.goals,
        &mut *table.borrow()?,
        options.require_size("expansions", 0)?,
    );
    table.failure().check()?;

    #[expect(clippy::cast_precision_loss, reason = "a table never has 2^53 entries")]
    Ok(changed as f64)
}
