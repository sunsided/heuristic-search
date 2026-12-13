//! Prints what the package must return, as JSON for `tests/golden.test.js`.
//!
//! The expected results come from direct calls of [`heuristic_search`] on this machine, not
//! from the WebAssembly module. Each case is the name of a JavaScript function, its arguments
//! and the expected result, or the name of a class, the arguments of its constructor and the
//! calls with their results. `{ "$function": name }` stands for a function in
//! `tests/functions.js`, which does the same as its namesake in [`functions`].

mod classes;
mod functions;
mod grid;
mod planners;
mod searches;
mod trials;

use heuristic_search_wasm::graph::{AnyGraph, GraphInput};
use heuristic_search_wasm::state::State;
use serde_json::{Value, json};

/// The expansion limit of the cases that have one.
const LIMIT: u64 = 5;

/// The expected results of all cases.
#[derive(Default)]
struct Cases(Vec<Value>);

impl Cases {
    /// Adds a call of a function.
    fn call(&mut self, name: &str, arguments: &Value, expected: &Value) {
        self.0
            .push(json!({ "name": name, "arguments": arguments, "expected": expected }));
    }

    /// Adds an object and calls of its methods, each `[method, arguments, result]`. The
    /// arguments are `null` for a property.
    fn object(&mut self, name: &str, arguments: &Value, calls: &[Value]) {
        self.0
            .push(json!({ "name": name, "arguments": arguments, "calls": calls }));
    }
}

/// A graph, its JSON form, two ends and how the cases estimate costs on it.
struct Scene {
    /// The graph in its JSON form.
    json: Value,
    /// The graph.
    graph: AnyGraph,
    /// The start.
    start: u32,
    /// The goal.
    goal: u32,
    /// The name of the heuristic to `goal` in `tests/functions.js`, or `None` for the default.
    heuristic: Option<&'static str>,
}

impl Scene {
    /// Parses the graph.
    fn new(json: Value, (start, goal): (u32, u32), heuristic: Option<&'static str>) -> Self {
        let input: GraphInput = serde_json::from_value(json.clone()).expect("valid JSON");

        Self {
            json,
            graph: input.try_into().expect("a valid graph"),
            start,
            goal,
            heuristic,
        }
    }

    /// The problem in its JSON form.
    fn problem(&self) -> Value {
        let mut problem = json!({ "graph": self.json, "start": self.start, "goal": self.goal });
        if let Some(name) = self.heuristic {
            problem["heuristic"] = json!({ "$function": name });
            problem["backwardHeuristic"] = json!({ "$function": "fromStart" });
        }

        problem
    }

    /// The start.
    fn start(&self) -> State {
        State::Id(self.start)
    }

    /// The goal.
    fn goal(&self) -> State {
        State::Id(self.goal)
    }
}

/// The rows of the grid: a wall with one door and a pocket.
const ROWS: [&str; 6] = [
    "........", //
    ".@@@@@..", ".....@..", ".@@@.@..", ".....@..", "........",
];

/// The grid, from inside the pocket to the other side.
fn grid_scene() -> Scene {
    Scene::new(json!({ "type": "grid", "rows": ROWS }), (19, 23), None)
}

/// A directed ring road of twelve vertices with detours and costs that are not whole.
/// Vertices are points on a line, see [`functions::to_goal`].
fn road_scene() -> Scene {
    let mut edges = Vec::new();
    for v in 0..12_u32 {
        edges.push(json!([v, (v + 1) % 12, 1.1]));
        edges.push(json!([(v + 1) % 12, v, 1.3]));
        if v % 3 == 0 && v + 4 < 12 {
            edges.push(json!([v, v + 4, 4.05]));
        }
        if v % 4 == 1 && v + 5 < 12 {
            edges.push(json!([v, v + 5, 6.7]));
        }
    }
    let graph = json!({
        "type": "edges",
        "vertexCount": 12,
        "edges": edges,
        "directed": true,
    });

    Scene::new(graph, (0, 8), Some("toGoal"))
}

fn main() {
    let mut cases = Cases::default();
    for scene in [grid_scene(), road_scene()] {
        searches::add(&mut cases, &scene);
        classes::add(&mut cases, &scene);
        trials::add(&mut cases, &scene);
        planners::add(&mut cases, &scene);
    }
    grid::add(&mut cases);

    println!("{}", Value::from(cases.0));
}
