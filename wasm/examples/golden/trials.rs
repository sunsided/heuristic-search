//! The real-time searches: two trials in one table. `tests/functions.js` has a function for
//! this, since a table cannot be an argument in JSON.

use heuristic_search::{
    self as hs, HeuristicFn, LearnedHeuristic, Limits, NonNegF64, TrialResult, Weight, heuristic_fn,
};
use heuristic_search_wasm::output;
use heuristic_search_wasm::state::{Action, Cost, State};
use serde_json::{Value, json};

use crate::{Cases, Scene};

/// A table over the heuristic of a scene.
type Table<'a> = LearnedHeuristic<State, Cost, HeuristicFn<Estimate<'a>>>;

/// A heuristic without a type of its own.
type Estimate<'a> = Box<dyn FnMut(&State) -> Option<Cost> + 'a>;

/// An empty table.
fn new_table(scene: &Scene) -> Table<'_> {
    let estimate: Estimate<'_> = Box::new(|state| Some(scene.estimate(state)));

    LearnedHeuristic::new(heuristic_fn(estimate))
}

/// Adds every real-time search.
pub fn add(cases: &mut Cases, scene: &Scene) {
    let (graph, all) = (&scene.graph, Limits::expansions(10_000));
    let goal = |state: &State| *state == scene.goal();
    let start = || scene.start();
    let ahead = json!({ "lookahead": 4, "maxExpansions": 10_000 });
    let plain = json!({ "maxExpansions": 10_000 });
    let mut batch = ahead.clone();
    batch["weight"] = json!(1.5);
    batch["batch"] = json!(2);

    two_trials(cases, scene, "lrtaStar", &plain, |table| {
        hs::lrta_star(graph, start(), &goal, table, all)
    });
    two_trials(cases, scene, "rtaStar", &plain, |table| {
        hs::rta_star(graph, start(), &goal, table, all)
    });
    two_trials(cases, scene, "lssLrtaStar", &ahead, |table| {
        hs::lss_lrta_star(graph, start(), &goal, table, 4, all)
    });
    two_trials(cases, scene, "rtaaStar", &ahead, |table| {
        hs::rtaa_star(graph, start(), &goal, table, 4, all)
    });
    two_trials(cases, scene, "lhbLrtaStar", &ahead, |table| {
        hs::lhb_lrta_star(graph, start(), &goal, table, 4, all)
    });
    two_trials(cases, scene, "lhbGbfs", &ahead, |table| {
        hs::lhb_gbfs(graph, start(), &goal, table, 4, all)
    });
    two_trials(cases, scene, "lhbBwaStar", &batch, |table| {
        hs::lhb_bwa_star(graph, start(), &goal, table, 4, Weight::new(3, 2), 2, all)
    });

    let mut table = new_table(scene);
    let changed = hs::lhb_update(graph, start(), &goal, &mut table, 6);
    let arguments = json!(["lhbUpdate", scene.problem(), { "expansions": 6 }, 1]);
    let expected = json!({ "results": [changed], "entries": entries(&table) });
    cases.call("$trials", &arguments, &expected);
}

/// Adds two trials of one search.
fn two_trials(
    cases: &mut Cases,
    scene: &Scene,
    name: &str,
    options: &Value,
    run: impl Fn(&mut Table<'_>) -> TrialResult<State, Action, Cost>,
) {
    let mut table = new_table(scene);
    let results = [(); 2].map(|()| output::trial(&run(&mut table)));
    let arguments = json!([name, scene.problem(), options, 2]);
    let expected = json!({ "results": results, "entries": entries(&table) });
    cases.call("$trials", &arguments, &expected);
}

/// The learned values in the order of the bindings.
fn entries(table: &Table<'_>) -> Vec<Value> {
    let mut entries: Vec<_> = table.iter().collect();
    entries.sort_by_key(|(state, _)| state.sort_key());

    entries
        .into_iter()
        .map(|(state, value)| json!([state.to_value(), value.map(NonNegF64::get)]))
        .collect()
}
