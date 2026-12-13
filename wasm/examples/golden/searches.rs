//! The searches that are functions and work on every graph.

use heuristic_search::{
    self as hs, EdgeSelector, EesEstimates, Goal, Limits, MhaWeights, Weight, focal_fn,
    heuristic_fn,
};
use heuristic_search_wasm::output::{self, AnyResult};
use heuristic_search_wasm::state::{Action, State};
use serde_json::{Value, json};

use crate::functions::{cost, id};
use crate::{Cases, LIMIT, Scene};

/// Adds every search.
pub fn add(cases: &mut Cases, scene: &Scene) {
    let goal = |state: &State| *state == scene.goal();
    blind(cases, scene, &goal);
    best_first(cases, scene, &goal);
    bounded(cases, scene, &goal);
    anytime(cases, scene, &goal);
    bidirectional(cases, scene);
    several_ends(cases, scene);
}

/// Adds a call with the problem of `scene`.
#[expect(
    clippy::needless_pass_by_value,
    reason = "every caller builds the options in place"
)]
fn search(cases: &mut Cases, scene: &Scene, name: &str, options: Value, result: &AnyResult) {
    cases.call(
        name,
        &json!([scene.problem(), options]),
        &output::search(result),
    );
}

/// The searches without a heuristic.
fn blind(cases: &mut Cases, scene: &Scene, goal: &impl Goal<State>) {
    let (g, s, all) = (&scene.graph, scene.start(), Limits::NONE);
    let few = Limits::expansions(LIMIT);
    let mut add = |name, options, result| search(cases, scene, name, options, &result);

    add("bfs", json!({}), hs::bfs(g, s.clone(), goal, all));
    add("dijkstra", json!({}), hs::dijkstra(g, s.clone(), goal, all));
    add(
        "dijkstra",
        json!({ "maxExpansions": LIMIT }),
        hs::dijkstra(g, s.clone(), goal, few),
    );
    add("dfs", json!({}), hs::dfs(g, s.clone(), goal, all));
    for depth in [2, 9] {
        add(
            "depthLimitedDfs",
            json!({ "depth": depth, "maxExpansions": 10_000 }),
            hs::depth_limited_dfs(g, s.clone(), goal, depth, Limits::expansions(10_000)),
        );
    }
    add(
        "iddfs",
        json!({ "maxExpansions": 10_000 }),
        hs::iddfs(g, s, goal, Limits::expansions(10_000)),
    );
}

/// The searches with one heuristic.
fn best_first(cases: &mut Cases, scene: &Scene, goal: &impl Goal<State>) {
    let (g, s, all) = (&scene.graph, scene.start(), Limits::NONE);
    let deep = Limits::expansions(10_000);
    let mut add = |name, options, result| search(cases, scene, name, options, &result);
    let h = || scene.forward();

    add("aStar", json!({}), hs::a_star(g, s.clone(), goal, h(), all));
    add(
        "weightedAStar",
        json!({ "weight": 2.5 }),
        hs::weighted_a_star(g, s.clone(), goal, h(), Weight::new(5, 2), all),
    );
    add("gbfs", json!({}), hs::gbfs(g, s.clone(), goal, h(), all));
    add(
        "fringeSearch",
        json!({}),
        hs::fringe_search(g, s.clone(), goal, h(), all),
    );
    add(
        "idaStar",
        json!({ "maxExpansions": 10_000 }),
        hs::ida_star(g, s.clone(), goal, h(), deep),
    );
    add(
        "idaStarTt",
        json!({ "capacity": 8, "maxExpansions": 10_000 }),
        hs::ida_star_tt(g, s.clone(), goal, h(), 8, deep),
    );
    add(
        "rbfs",
        json!({ "maxExpansions": 10_000 }),
        hs::rbfs(g, s.clone(), goal, h(), deep),
    );
    for memory in [4, 40] {
        add(
            "smaStar",
            json!({ "memory": memory, "maxExpansions": 10_000 }),
            hs::sma_star(g, s.clone(), goal, h(), memory, deep),
        );
    }
    for width in [1, 3] {
        add(
            "beamSearch",
            json!({ "width": width }),
            hs::beam_search(g, s.clone(), goal, h(), width, all),
        );
    }
}

/// The searches with a bound, and those with functions of their own.
fn bounded(cases: &mut Cases, scene: &Scene, goal: &impl Goal<State>) {
    let (g, s, all) = (&scene.graph, scene.start(), Limits::NONE);
    let mut add = |name, options, result| search(cases, scene, name, options, &result);
    let h = || scene.forward();
    let by_id = || heuristic_fn(|state: &State| Some(cost(f64::from(id(state)))));
    let (weight, half) = (Weight::new(3, 2), json!({ "$function": "byId" }));

    add(
        "dps",
        json!({ "weight": 1.5 }),
        hs::dps(g, s.clone(), goal, h(), weight, all),
    );
    add(
        "focalSearch",
        json!({ "weight": 1.5, "focal": { "$function": "negativeId" } }),
        hs::focal_search(
            g,
            s.clone(),
            goal,
            h(),
            focal_fn(|state: &State| -i64::from(id(state))),
            weight,
            all,
        ),
    );
    let estimates = EesEstimates {
        admissible: h(),
        cost_to_go: by_id(),
        distance_to_go: by_id(),
    };
    add(
        "ees",
        json!({ "weight": 1.5, "costToGo": half, "distanceToGo": half }),
        hs::ees(g, s.clone(), goal, estimates, weight, all),
    );
    let weights = MhaWeights {
        heuristic: weight,
        anchor: Weight::integer(2),
    };
    add(
        "mhaStar",
        json!({ "heuristics": [half], "heuristicWeight": 1.5, "anchorWeight": 2 }),
        hs::mha_star(g, s.clone(), goal, h(), [by_id()], weights, all),
    );
    for (name, selector) in [
        ("forward", EdgeSelector::Forward),
        ("reverse", EdgeSelector::Reverse),
        ("alternate", EdgeSelector::Alternate),
        ("bisection", EdgeSelector::Bisection),
        ("all", EdgeSelector::All),
    ] {
        let evaluate = |from: &State, _: &Action, to: &State| {
            (!(id(from) + id(to)).is_multiple_of(5)).then(|| cost(2.5))
        };
        add(
            "lazySp",
            json!({ "selector": name, "evaluate": { "$function": "evaluate" } }),
            hs::lazy_sp(g, s.clone(), goal, h(), evaluate, selector, all),
        );
    }
}

/// The searches that improve their solution.
fn anytime(cases: &mut Cases, scene: &Scene, goal: &impl Goal<State>) {
    let (g, s, all) = (&scene.graph, scene.start(), Limits::NONE);
    let few = Limits::expansions(2 * LIMIT);
    let h = || scene.forward();
    let mut add = |name: &str, options: Value, result| {
        cases.call(
            name,
            &json!([scene.problem(), options]),
            &output::anytime(&result),
        );
    };

    let weights = [Weight::integer(3), Weight::new(3, 2), Weight::ONE];
    for (options, limit) in [
        (json!({ "weights": [3, 1.5, 1] }), all),
        (
            json!({ "weights": [3, 1.5, 1], "maxExpansions": 2 * LIMIT }),
            few,
        ),
    ] {
        add(
            "araStar",
            options,
            hs::ara_star(g, s.clone(), goal, h(), weights, |_, _| {}, limit),
        );
    }
    add(
        "anaStar",
        json!({}),
        hs::ana_star(g, s.clone(), goal, h(), |_, _| {}, all),
    );
    add(
        "beamStackSearch",
        json!({ "width": 2 }),
        hs::beam_stack_search(g, s, goal, h(), 2, |_| {}, all),
    );
}

/// The searches from both ends.
fn bidirectional(cases: &mut Cases, scene: &Scene) {
    let (graph, start, all) = (&scene.graph, scene.start(), Limits::NONE);
    let mut add = |name, result| search(cases, scene, name, json!({}), &result);
    let goals = [scene.goal()];
    let (f, b) = (|| scene.forward(), || scene.backward());

    let (s, g) = (|| start.clone(), || goals.clone());
    add(
        "bidirectionalBfs",
        hs::bidirectional_bfs(graph, s(), g(), all),
    );
    add(
        "bidirectionalDijkstra",
        hs::bidirectional_dijkstra(graph, s(), g(), all),
    );
    add("nbs", hs::nbs(graph, s(), g(), f(), b(), all));
    add("dibbs", hs::dibbs(graph, s(), g(), f(), b(), all));
    add("baeStar", hs::bae_star(graph, s(), g(), f(), b(), all));
    add("mm", hs::mm(graph, s(), g(), f(), b(), all));
}

/// Several starts and goals.
fn several_ends(cases: &mut Cases, scene: &Scene) {
    let problem = json!({
        "graph": scene.json,
        "starts": [scene.start, 1],
        "goals": [scene.goal, 11],
        "heuristic": { "$function": "zero" },
        "backwardHeuristic": { "$function": "zero" },
    });
    let starts = [scene.start(), State::Id(1)];
    let goals = [scene.goal(), State::Id(11)];
    let goal = |state: &State| goals.contains(state);
    let zero = || hs::Zero;
    let mut add = |name, result| {
        cases.call(name, &json!([problem, {}]), &output::search(&result));
    };

    let (graph, all) = (&scene.graph, Limits::NONE);
    add(
        "aStar",
        hs::a_star_multi(graph, starts.clone(), &goal, zero(), all),
    );
    add(
        "nbs",
        hs::nbs_multi(graph, starts.clone(), goals.clone(), zero(), zero(), all),
    );
}
