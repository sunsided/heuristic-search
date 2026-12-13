//! The classes for resumed searches and for many queries on one graph.

use heuristic_search::{
    self as hs, ContractionHierarchy, EightConnected, FlowField, GridCell, Hierarchy,
    LandmarkSelection, Landmarks, Limits, Octile, Weight, hierarchical_a_star,
};
use heuristic_search_wasm::contraction::space;
use heuristic_search_wasm::graph::AnyGraph;
use heuristic_search_wasm::output;
use heuristic_search_wasm::state::{Cost, State};
use serde_json::{Value, json};

use crate::functions::{distance, id};
use crate::{Cases, LIMIT, Scene};

/// Adds every class.
pub fn add(cases: &mut Cases, scene: &Scene) {
    resumed(cases, scene);
    flow(cases, scene);
    landmarks(cases, scene);
    contraction(cases, scene);
    regions(cases, scene);
    clusters(cases, scene);
}

/// Every order of a search that goes on after its limit.
fn resumed(cases: &mut Cases, scene: &Scene) {
    let (graph, start) = (&scene.graph, scene.start());
    let goal = |state: &State| *state == scene.goal();
    let h = || scene.forward();
    let searches = [
        (
            json!({}),
            hs::AStarSearch::new(graph, start.clone(), &goal, h()),
        ),
        (
            json!({ "algorithm": "weightedAStar", "weight": 2 }),
            hs::AStarSearch::new_weighted(graph, start.clone(), &goal, h(), Weight::integer(2)),
        ),
        (
            json!({ "algorithm": "gbfs" }),
            hs::AStarSearch::new_gbfs(graph, start.clone(), &goal, h()),
        ),
    ];
    for (options, mut search) in searches {
        let mut calls = Vec::new();
        for limit in [LIMIT, 1000] {
            let result = search.compute(graph, &goal, Limits::expansions(limit));
            let options = json!([{ "maxExpansions": limit }]);
            calls.push(json!(["compute", options, output::search(&result)]));
        }
        calls.push(json!(["stats", null, output::stats(search.stats())]));
        cases.object("AStarSearch", &json!([scene.problem(), options]), &calls);
    }
}

/// A flow field and one for another goal.
fn flow(cases: &mut Cases, scene: &Scene) {
    let mut field = FlowField::build(&scene.graph, [scene.goal()], Limits::NONE);
    let mut calls = ask(&field);
    field.rebuild(
        &scene.graph,
        [State::Id(2), State::Id(3)],
        Limits::expansions(LIMIT),
    );
    let arguments = json!([{ "goals": [2, 3] }, { "maxExpansions": LIMIT }]);
    calls.push(json!(["rebuild", arguments, null]));
    calls.extend(ask(&field));

    let problem = json!({ "graph": scene.json, "goal": scene.goal });
    cases.object("FlowField", &json!([problem]), &calls);
}

/// Questions to a flow field.
fn ask(field: &FlowField<State, heuristic_search_wasm::state::Action, Cost>) -> Vec<Value> {
    let mut calls = vec![
        json!(["complete", null, field.is_complete()]),
        json!(["stats", null, output::stats(field.stats())]),
    ];
    for state in [0, 1, 4] {
        let vertex = State::Id(state);
        let next = field.next(&vertex).map(|(action, state, cost)| {
            json!({ "action": action.to_value(), "state": state.to_value(), "cost": cost.get() })
        });
        calls.push(json!(["cost", [state], field.cost(&vertex).map(Cost::get)]));
        calls.push(json!(["next", [state], next]));
        let path = field.path(&vertex).as_ref().map(output::solution);
        calls.push(json!(["path", [state], path]));
    }

    calls
}

/// Both ways to pick landmarks.
fn landmarks(cases: &mut Cases, scene: &Scene) {
    for (name, selection) in [
        ("farthest", LandmarkSelection::Farthest),
        ("avoidance", LandmarkSelection::Avoidance),
    ] {
        let tables = Landmarks::build(&scene.graph, scene.start(), 3, selection);
        let picked: Vec<Value> = tables.landmarks().map(State::to_value).collect();
        let mut calls = vec![json!(["landmarks", null, picked])];
        for (from, to) in [(0, 7), (7, 0), (4, 4), (2, 11)] {
            let bound = tables.lower_bound(&State::Id(from), &State::Id(to));
            calls.push(json!(["lowerBound", [from, to], bound.map(Cost::get)]));
        }

        let settings = json!({
            "graph": scene.json,
            "start": scene.start,
            "count": 3,
            "selection": name,
        });
        cases.object("Landmarks", &json!([settings]), &calls);
    }
}

/// A contraction hierarchy.
fn contraction(cases: &mut Cases, scene: &Scene) {
    let count = scene.graph.vertex_count().expect("the graph is data");
    let hierarchy = ContractionHierarchy::build(&scene.graph, (0..count).map(State::Id));
    let result = hierarchy.query(scene.start(), scene.goal());
    let mut calls = vec![
        json!(["size", null, hierarchy.len()]),
        json!(["shortcutCount", null, hierarchy.shortcut_count()]),
        json!([
            "query",
            [{ "start": scene.start, "goal": scene.goal }],
            output::search(&result)
        ]),
    ];
    for state in [0, 5] {
        let vertex = State::Id(state);
        calls.push(json!(["rank", [state], hierarchy.rank(&vertex)]));
        let forward = space(&hierarchy.forward_search_space(&vertex));
        calls.push(json!(["forwardSearchSpace", [state], forward]));
        let backward = space(&hierarchy.backward_search_space(&vertex));
        calls.push(json!(["backwardSearchSpace", [state], backward]));
    }

    cases.object(
        "ContractionHierarchy",
        &json!([{ "graph": scene.json }]),
        &calls,
    );
}

/// A hierarchy over regions, which are blocks of six ids.
fn regions(cases: &mut Cases, scene: &Scene) {
    let graph = &scene.graph;
    let count = graph.vertex_count().expect("the graph is data");
    let region = |state: &State| (id(state) / 6) as usize;
    let estimate = distance(graph);
    let hierarchy = Hierarchy::new(graph, region, (0..count).map(State::Id), estimate);
    let result = hierarchical_a_star(
        graph,
        &hierarchy,
        scene.start(),
        scene.goal(),
        estimate,
        Limits::NONE,
    );

    let settings = json!({ "graph": scene.json, "regions": { "$function": "sixth" } });
    let query = json!([{ "start": scene.start, "goal": scene.goal }]);
    let calls = [json!(["query", query, output::search(&result)])];
    cases.object("Hierarchy", &json!([settings]), &calls);
}

/// A hierarchy over square clusters, if the graph is a grid.
fn clusters(cases: &mut Cases, scene: &Scene) {
    let AnyGraph::Grid(grid) = &scene.graph else {
        return;
    };

    let hierarchy = Hierarchy::grid(grid, 3);
    let mut calls = Vec::new();
    for limit in [LIMIT, 1000] {
        let result = hierarchical_a_star(
            &EightConnected(grid),
            &hierarchy,
            grid.cell(scene.start),
            grid.cell(scene.goal),
            |a: &GridCell, b: &GridCell| Octile::between(*a, *b),
            Limits::expansions(limit),
        );
        let query = json!([
            { "start": scene.start, "goal": scene.goal },
            { "maxExpansions": limit },
        ]);
        let expected = output::search(&output::octile(grid, result));
        calls.push(json!(["query", query, expected]));
    }

    let settings = json!({ "graph": scene.json, "clusterSize": 3 });
    cases.object("Hierarchy", &json!([settings]), &calls);
}
