//! The planners for changing graphs.

use heuristic_search::{
    AdStar, AdStarMulti, DStarLite, DStarLiteMulti, DynamicGraph, DynamicResult, Limits, LpaStar,
    LpaStarMulti, RealTimeDStar, Weight,
};
use heuristic_search_wasm::dynamic::{Changing, step_name};
use heuristic_search_wasm::graph::{AnyGraph, GraphInput};
use heuristic_search_wasm::output;
use heuristic_search_wasm::state::State;
use serde_json::{Value, json};

use crate::functions::distance;
use crate::{Cases, Scene};

/// A change of the graph: the call that makes it, the graph afterwards and the edges that
/// differ.
struct Change {
    /// The method and its arguments.
    call: Value,
    /// The graph after the change.
    graph: Changing,
    /// The changed edges.
    edges: Vec<(State, State)>,
}

impl Change {
    /// Takes the changed graph from its JSON form, so that the methods of the bindings that
    /// change a graph are tested too.
    fn new(call: Value, after: Value) -> Self {
        let input: GraphInput = serde_json::from_value(after).expect("valid JSON");
        let graph: AnyGraph = input.try_into().expect("a valid graph");
        let count = graph.vertex_count().expect("the graph is data");
        let all = || (0..count).map(State::Id);

        Self {
            call,
            graph: Changing::new(graph).expect("positive costs"),
            edges: all()
                .flat_map(|a| all().map(move |b| (a.clone(), b)))
                .collect(),
        }
    }
}

/// Two changes: one closes the cheapest path, the other opens a new one.
fn changes(scene: &Scene) -> [Change; 2] {
    let mut graph = scene.json.clone();
    let mut change = |call: Value, edit: &dyn Fn(&mut Value)| {
        edit(&mut graph);

        Change::new(call, graph.clone())
    };

    if graph_is_grid(scene) {
        return [
            change(json!(["setFree", [41, false], null]), &|graph| {
                graph["rows"][5] = json!(".@......");
            }),
            change(json!(["setFree", [21, true], null]), &|graph| {
                graph["rows"][2] = json!("........");
            }),
        ];
    }

    [
        change(
            json!(["setCost", [0, 1, { "$function": "infinity" }], null]),
            &|graph| {
                let edges = graph["edges"].as_array_mut().expect("an array");
                edges.retain(|edge| edge[0] != 0 || edge[1] != 1);
            },
        ),
        change(json!(["setCost", [2, 8, 0.5], null]), &|graph| {
            let edges = graph["edges"].as_array_mut().expect("an array");
            edges.push(json!([2, 8, 0.5]));
        }),
    ]
}

/// Returns `true` if the graph of `scene` is a grid.
fn graph_is_grid(scene: &Scene) -> bool {
    matches!(scene.graph, AnyGraph::Grid(_))
}

/// Records a computation.
fn computed<G: DynamicGraph<Vertex = State, Cost = heuristic_search::NonNegF64>>(
    result: &DynamicResult<G>,
) -> Value {
    json!(["compute", [], output::search(result)])
}

/// Adds every planner.
pub fn add(cases: &mut Cases, scene: &Scene) {
    let graph = Changing::new(scene.graph.clone()).expect("positive costs");
    let d = distance(&scene.graph);
    let (s, g) = (|| scene.start(), || scene.goal());
    let both = || [scene.start(), State::Id(0)];
    let (one, many) = (
        json!({ "start": scene.start }),
        json!({ "starts": [scene.start, 0] }),
    );
    let (none, double): (Option<Value>, _) = (None, Some(json!({ "weight": 2 })));
    let two = Weight::integer(2);

    /// Adds a planner that sees both changes.
    macro_rules! planner {
        ($name:literal, $starts:expr, $options:expr, $planner:expr) => {{
            let mut planner = $planner;
            let mut calls = vec![computed::<Changing>(&planner.compute(&graph, Limits::NONE))];
            for change in changes(scene) {
                for (from, to) in &change.edges {
                    planner.edge_changed(&change.graph, from, to);
                }
                calls.push(change.call);
                calls.push(computed::<Changing>(
                    &planner.compute(&change.graph, Limits::NONE),
                ));
            }

            let mut problem = $starts.clone();
            problem["graph"] = scene.json.clone();
            problem["goal"] = json!(scene.goal);
            let arguments: Value = [problem].into_iter().chain($options.clone()).collect();
            cases.object($name, &arguments, &calls);
        }};
    }

    planner!("LpaStar", one, none, LpaStar::new(&graph, s(), g(), d));
    planner!(
        "LpaStar",
        many,
        none,
        LpaStarMulti::new(&graph, both(), g(), d)
    );
    planner!("DStarLite", one, none, DStarLite::new(&graph, s(), g(), d));
    planner!(
        "DStarLite",
        many,
        none,
        DStarLiteMulti::new(&graph, both(), g(), d)
    );
    planner!("AdStar", one, double, AdStar::new(&graph, s(), g(), d, two));
    planner!(
        "AdStar",
        many,
        double,
        AdStarMulti::new(&graph, both(), g(), d, two)
    );

    moving(cases, scene, &graph);
    agent(cases, scene, &graph);
}

/// The methods that only some planners have.
fn moving(cases: &mut Cases, scene: &Scene, graph: &Changing) {
    let mut planner = AdStar::new(
        graph,
        scene.start(),
        scene.goal(),
        distance(&scene.graph),
        Weight::integer(3),
    );
    let mut calls = vec![computed::<Changing>(&planner.compute(graph, Limits::NONE))];
    planner.set_weight(Weight::ONE);
    calls.push(json!(["setWeight", [1], null]));
    calls.push(computed::<Changing>(&planner.compute(graph, Limits::NONE)));
    planner.move_start(State::Id(4));
    calls.push(json!(["moveStart", [4], null]));
    calls.push(computed::<Changing>(&planner.compute(graph, Limits::NONE)));
    calls.push(json!(["stats", null, output::stats(planner.stats())]));

    let problem = json!({ "graph": scene.json, "start": scene.start, "goal": scene.goal });
    cases.object("AdStar", &json!([problem, { "weight": 3 }]), &calls);
}

/// Real-time D* with a change on the way.
fn agent(cases: &mut Cases, scene: &Scene, graph: &Changing) {
    let estimate = distance(&scene.graph);
    let share = Weight::new(1, 4);
    let mut agent = RealTimeDStar::new(graph, scene.start(), scene.goal(), estimate, share);
    let mut calls = Vec::new();
    let step = |agent: &mut RealTimeDStar<_, _, _>, graph: &Changing, calls: &mut Vec<_>| {
        let step = agent.step(graph, 4);
        calls.push(json!(["step", [4], step_name(step)]));
        calls.push(json!(["position", null, agent.position().to_value()]));
    };
    step(&mut agent, graph, &mut calls);
    let [change, _] = changes(scene);
    for (from, to) in &change.edges {
        agent.edge_changed(&change.graph, from, to);
    }
    calls.push(change.call);
    for _ in 0..40 {
        step(&mut agent, &change.graph, &mut calls);
    }
    calls.push(json!(["stats", null, output::stats(agent.stats())]));
    calls.push(json!(["intoTrial", [], output::trial(&agent.into_trial())]));

    let problem = json!({ "graph": scene.json, "start": scene.start, "goal": scene.goal });
    cases.object(
        "RealTimeDStar",
        &json!([problem, { "localShare": 0.25 }]),
        &calls,
    );
}
