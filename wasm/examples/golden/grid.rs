//! The searches that need a grid.

use heuristic_search::{self as hs, FieldDStar, Limits, UniformGrid as _};
use heuristic_search_wasm::graph::{AnyGraph, Grid};
use heuristic_search_wasm::output;
use heuristic_search_wasm::state::Cost;
use serde_json::{Value, json};

use crate::functions::cost;
use crate::{Cases, LIMIT, ROWS, grid_scene};

/// Adds every case.
pub fn add(cases: &mut Cases) {
    let scene = grid_scene();
    let AnyGraph::Grid(grid) = &scene.graph else {
        unreachable!("the scene is a grid");
    };
    let (start, goal) = (grid.cell(scene.start), grid.cell(scene.goal));

    for (options, limit) in [
        (json!({}), Limits::NONE),
        (json!({ "maxExpansions": LIMIT }), Limits::expansions(LIMIT)),
    ] {
        let arguments = json!([scene.problem(), options]);
        let mut add = |name: &str, expected: &Value| cases.call(name, &arguments, expected);
        let result = hs::jps(grid, start, goal, limit);
        add("jps", &output::search(&output::octile(grid, result)));
        let result = hs::theta_star(grid, start, goal, limit);
        add(
            "thetaStar",
            &output::search(&output::any_angle(grid, result)),
        );
        let result = hs::lazy_theta_star(grid, start, goal, limit);
        add(
            "lazyThetaStar",
            &output::search(&output::any_angle(grid, result)),
        );
    }

    let mut routes = hs::JpsRoutes::new(grid, start, goal);
    let mut calls = Vec::new();
    for limit in [1, LIMIT, 1000, 1000, 1000] {
        let result = routes.next_route(Limits::expansions(limit));
        let expected = output::search(&output::octile(grid, result));
        calls.push(json!(["nextRoute", [{ "maxExpansions": limit }], expected]));
    }
    calls.push(json!(["stats", null, output::stats(routes.stats())]));
    cases.object("JpsRoutes", &json!([scene.problem()]), &calls);

    field(cases);
}

/// Field D* with costs, a moving start and a blocked cell.
fn field(cases: &mut Cases) {
    let rows: Vec<String> = ROWS.iter().map(|&row| row.to_owned()).collect();
    let costs: Vec<Vec<Option<f64>>> = (0..6_u32)
        .map(|y| {
            (0..8_u32)
                .map(|x| Some(1.0 + f64::from((x * y) % 3) * 0.7))
                .collect()
        })
        .collect();
    let mut grid = Grid::new(&rows, Some(&costs)).expect("a valid grid");
    assert_eq!(grid.width(), 8);

    let mut planner = FieldDStar::new(&grid, (2, 3), (8, 3), cost(1.0));
    let mut calls = Vec::new();
    let compute = |planner: &mut FieldDStar, grid: &Grid, calls: &mut Vec<Value>| {
        let result = output::search(&planner.compute(grid, Limits::NONE));
        calls.push(json!(["compute", [], result]));
        let cost = planner.interpolated_cost().map(Cost::get);
        calls.push(json!(["interpolatedCost", [], cost]));
    };
    compute(&mut planner, &grid, &mut calls);

    planner.move_start((1, 4));
    calls.push(json!(["moveStart", [[1, 4]], null]));
    grid.set((6, 0), Some(cost(4.25)));
    planner.cell_changed(&grid, 6, 0);
    calls.push(json!(["setCost", [[6, 0], 4.25], null]));
    grid.set((5, 5), None);
    planner.cell_changed(&grid, 5, 5);
    calls.push(json!(["setCost", [[5, 5], { "$function": "infinity" }], null]));
    compute(&mut planner, &grid, &mut calls);
    calls.push(json!(["start", null, [1, 4]]));
    calls.push(json!(["goal", null, [8, 3]]));
    calls.push(json!(["stats", null, output::stats(planner.stats())]));

    let problem = json!({ "rows": ROWS, "costs": costs, "start": [2, 3], "goal": [8, 3] });
    cases.object("FieldDStar", &json!([problem]), &calls);
}
