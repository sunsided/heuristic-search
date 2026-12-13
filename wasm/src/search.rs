//! The searches from the starts: blind, best-first, depth-first, beam and anytime.

use heuristic_search::{self as hs, EdgeSelector, MhaWeights, Solution};
use serde::Deserialize;
use wasm_bindgen::prelude::*;

use crate::bridge::{Limit, error, write};
use crate::callback::{Callback, Failure};
use crate::fields::{Fields, LIMITS};
use crate::heuristic::Estimate;
use crate::output::{self, AnyResult};
use crate::problem::Problem;
use crate::state::{Action, Cost, State};

/// What a search needs besides its own options.
pub struct Run {
    /// The problem.
    pub problem: Problem,
    /// The options.
    pub options: Fields,
    /// When to stop.
    pub limit: Limit,
    /// Where the errors of callbacks go.
    pub failure: Failure,
}

impl Run {
    /// Reads a problem and the options of a search, which are [`LIMITS`] and `known`.
    ///
    /// # Errors
    ///
    /// Returns an `Error` if one of them is invalid.
    pub fn new(problem: &JsValue, options: &JsValue, known: &[&str]) -> Result<Self, JsValue> {
        let failure = Failure::default();

        Self::with(Problem::read(problem, &failure)?, options, known, failure)
    }

    /// As [`Run::new`], for a problem that is already there.
    ///
    /// # Errors
    ///
    /// Returns an `Error` if the options are invalid.
    pub fn with(
        problem: Problem,
        options: &JsValue,
        known: &[&str],
        failure: Failure,
    ) -> Result<Self, JsValue> {
        let options = Fields::new("options", options, &[&LIMITS, known])?;

        Ok(Self {
            problem,
            limit: options.limit(&failure)?,
            options,
            failure,
        })
    }

    /// Returns `result` to JavaScript, unless a callback failed.
    ///
    /// # Errors
    ///
    /// Returns the error of the callback.
    pub fn finish(&self, result: &AnyResult) -> Result<JsValue, JsValue> {
        self.failure.check()?;

        write(&output::search(result))
    }
}

/// Defines the binding of `$search`. `$heuristic` is the field of the problem it takes, and
/// `$read` reads its one option `$key`, whose smallest value is `$min`.
macro_rules! search {
    (
        $(#[$doc:meta])* $name:ident, $js:ident, $search:ident
        $(, $heuristic:ident)? $(; $key:literal, $read:ident($min:literal))?
    ) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// Returns an `Error` for invalid arguments, or the error of a callback.
        #[wasm_bindgen(js_name = $js)]
        pub fn $name(problem: &JsValue, options: &JsValue) -> Result<JsValue, JsValue> {
            let run = Run::new(problem, options, &[$($key)?])?;
            let result = hs::$search(
                &run.problem.graph,
                run.problem.starts.clone(),
                &run.problem.goals,
                $(run.problem.$heuristic.clone(),)?
                $(run.options.$read($key, $min)?,)?
                run.limit.clone(),
            );

            run.finish(&result)
        }
    };
}

search!(
    /// See [`heuristic_search::bfs()`].
    bfs,
    bfs,
    bfs_multi
);
search!(
    /// See [`heuristic_search::dijkstra`].
    dijkstra,
    dijkstra,
    dijkstra_multi
);
search!(
    /// See [`heuristic_search::dfs`].
    dfs,
    dfs,
    dfs_multi
);
search!(
    /// See [`heuristic_search::depth_limited_dfs`].
    depth_limited_dfs, depthLimitedDfs, depth_limited_dfs_multi; "depth", require_size(0)
);
search!(
    /// See [`heuristic_search::iddfs`].
    iddfs,
    iddfs,
    iddfs_multi
);
search!(
    /// See [`heuristic_search::a_star`].
    a_star,
    aStar,
    a_star_multi,
    heuristic
);
search!(
    /// See [`heuristic_search::weighted_a_star`].
    weighted_a_star, weightedAStar, weighted_a_star_multi, heuristic; "weight", require_weight(0.0)
);
search!(
    /// See [`heuristic_search::gbfs`].
    gbfs,
    gbfs,
    gbfs_multi,
    heuristic
);
search!(
    /// See [`heuristic_search::fringe_search`].
    fringe_search,
    fringeSearch,
    fringe_search_multi,
    heuristic
);
search!(
    /// See [`heuristic_search::ida_star`].
    ida_star,
    idaStar,
    ida_star_multi,
    heuristic
);
search!(
    /// See [`heuristic_search::ida_star_tt`].
    ida_star_tt, idaStarTt, ida_star_tt_multi, heuristic; "capacity", require_capacity(0)
);
search!(
    /// See [`heuristic_search::rbfs()`].
    rbfs,
    rbfs,
    rbfs_multi,
    heuristic
);
search!(
    /// See [`heuristic_search::sma_star`].
    sma_star, smaStar, sma_star_multi, heuristic; "memory", require_size(0)
);
search!(
    /// See [`heuristic_search::beam_search`].
    beam_search, beamSearch, beam_search_multi, heuristic; "width", require_size(1)
);
search!(
    /// See [`heuristic_search::dps`].
    dps, dps, dps_multi, heuristic; "weight", require_weight(1.0)
);

/// See [`heuristic_search::mha_star`].
///
/// # Errors
///
/// Returns an `Error` for invalid arguments, or the error of a callback.
#[wasm_bindgen(js_name = mhaStar)]
pub fn mha_star(problem: &JsValue, options: &JsValue) -> Result<JsValue, JsValue> {
    let run = Run::new(
        problem,
        options,
        &["heuristics", "heuristicWeight", "anchorWeight"],
    )?;
    let heuristics = run.options.require("heuristics")?;
    let heuristics = heuristics
        .dyn_ref::<js_sys::Array>()
        .ok_or_else(|| error("heuristics must be an array"))?
        .iter()
        .map(|value| Estimate::read("heuristics", &value, &run.failure))
        .collect::<Result<Vec<_>, _>>()?;
    let weights = MhaWeights {
        heuristic: run.options.require_weight("heuristicWeight", 1.0)?,
        anchor: run.options.require_weight("anchorWeight", 1.0)?,
    };
    let result = hs::mha_star_multi(
        &run.problem.graph,
        run.problem.starts.clone(),
        &run.problem.goals,
        run.problem.heuristic.clone(),
        heuristics,
        weights,
        run.limit.clone(),
    );

    run.finish(&result)
}

/// [`EdgeSelector`] for serde.
#[derive(Debug, Clone, Copy, Default, Deserialize)]
#[serde(rename_all = "camelCase")]
enum SelectorOption {
    /// [`EdgeSelector::Forward`].
    #[default]
    Forward,
    /// [`EdgeSelector::Reverse`].
    Reverse,
    /// [`EdgeSelector::Alternate`].
    Alternate,
    /// [`EdgeSelector::Bisection`].
    Bisection,
    /// [`EdgeSelector::All`].
    All,
}

impl From<SelectorOption> for EdgeSelector {
    fn from(option: SelectorOption) -> Self {
        match option {
            SelectorOption::Forward => Self::Forward,
            SelectorOption::Reverse => Self::Reverse,
            SelectorOption::Alternate => Self::Alternate,
            SelectorOption::Bisection => Self::Bisection,
            SelectorOption::All => Self::All,
        }
    }
}

/// See [`heuristic_search::lazy_sp`].
///
/// # Errors
///
/// Returns an `Error` for invalid arguments, or the error of a callback.
#[wasm_bindgen(js_name = lazySp)]
pub fn lazy_sp(problem: &JsValue, options: &JsValue) -> Result<JsValue, JsValue> {
    let run = Run::new(problem, options, &["evaluate", "selector"])?;
    let evaluate = Callback::new("evaluate", &run.options.require("evaluate")?, &run.failure)?;
    let selector: SelectorOption = run.options.data("selector")?.unwrap_or_default();
    let result = hs::lazy_sp_multi(
        &run.problem.graph,
        run.problem.starts.clone(),
        &run.problem.goals,
        run.problem.heuristic.clone(),
        |from: &State, action: &Action, to: &State| {
            evaluate.cost(&[from.to_js(), action.to_js(), to.to_js()])
        },
        selector.into(),
        run.limit.clone(),
    );

    run.finish(&result)
}

/// The function that an anytime search calls with each better solution.
struct OnSolution(Option<Callback>);

impl OnSolution {
    /// Reads the option `onSolution`.
    fn read(run: &Run) -> Result<Self, JsValue> {
        run.options.callback("onSolution", &run.failure).map(Self)
    }

    /// Calls the function with a solution and the bound it was found with, if there is one.
    fn call(&self, solution: &Solution<State, Action, Cost>, bound: Option<Cost>) {
        let Some(function) = &self.0 else {
            return;
        };

        if let Ok(solution) = write(&output::solution(solution)) {
            let bound = bound.map_or(JsValue::UNDEFINED, |bound| bound.get().into());
            function.call(&[solution, bound], |_| Ok(()));
        }
    }
}

/// See [`heuristic_search::ara_star`].
///
/// # Errors
///
/// Returns an `Error` for invalid arguments, or the error of a callback.
#[wasm_bindgen(js_name = araStar)]
pub fn ara_star(problem: &JsValue, options: &JsValue) -> Result<JsValue, JsValue> {
    let run = Run::new(problem, options, &["weights", "onSolution"])?;
    let on_solution = OnSolution::read(&run)?;
    let weights = run.options.require_weights("weights", 1.0)?;
    let result = hs::ara_star_multi(
        &run.problem.graph,
        run.problem.starts.clone(),
        &run.problem.goals,
        run.problem.heuristic.clone(),
        weights,
        |solution: &_, bound| on_solution.call(solution, Some(bound)),
        run.limit.clone(),
    );
    run.failure.check()?;

    write(&output::anytime(&result))
}

/// See [`heuristic_search::ana_star`].
///
/// # Errors
///
/// Returns an `Error` for invalid arguments, or the error of a callback.
#[wasm_bindgen(js_name = anaStar)]
pub fn ana_star(problem: &JsValue, options: &JsValue) -> Result<JsValue, JsValue> {
    let run = Run::new(problem, options, &["onSolution"])?;
    let on_solution = OnSolution::read(&run)?;
    let result = hs::ana_star_multi(
        &run.problem.graph,
        run.problem.starts.clone(),
        &run.problem.goals,
        run.problem.heuristic.clone(),
        |solution: &_, bound| on_solution.call(solution, Some(bound)),
        run.limit.clone(),
    );
    run.failure.check()?;

    write(&output::anytime(&result))
}

/// See [`heuristic_search::beam_stack_search`].
///
/// # Errors
///
/// Returns an `Error` for invalid arguments, or the error of a callback.
#[wasm_bindgen(js_name = beamStackSearch)]
pub fn beam_stack_search(problem: &JsValue, options: &JsValue) -> Result<JsValue, JsValue> {
    let run = Run::new(problem, options, &["width", "onSolution"])?;
    let on_solution = OnSolution::read(&run)?;
    let width = run.options.require_size("width", 1)?;
    let result = hs::beam_stack_search_multi(
        &run.problem.graph,
        run.problem.starts.clone(),
        &run.problem.goals,
        run.problem.heuristic.clone(),
        width,
        |solution: &_| on_solution.call(solution, None),
        run.limit.clone(),
    );
    run.failure.check()?;

    write(&output::anytime(&result))
}
