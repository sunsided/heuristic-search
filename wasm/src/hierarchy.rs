//! Planning over regions: the class `Hierarchy`.

use std::collections::HashMap;

use heuristic_search::{
    self as hs, EightConnected, GridCell, GridClusters, Octile, Regions, hierarchical_a_star_multi,
};
use wasm_bindgen::prelude::*;

use crate::bridge::{Limit, error, write};
use crate::callback::{Callback, Failure, describe};
use crate::contraction::seeds;
use crate::fields::{Fields, LIMITS, whole};
use crate::graph::{AnyGraph, Grid};
use crate::heuristic::{Distance, distance};
use crate::output::{self, AnyResult};
use crate::problem::ends;
use crate::state::{Cost, State};

/// The region of every state, asked once.
#[derive(Debug, Clone)]
pub struct RegionMap(HashMap<State, usize>);

impl RegionMap {
    /// Asks `function` for the region of each of `states`.
    fn new(function: &Callback, states: &[State]) -> Self {
        let region = |state: &State| {
            function
                .call(&[state.to_js()], |value| {
                    whole(value).ok_or_else(|| {
                        format!("expected a whole number from 0, got {}", describe(value))
                    })
                })
                .unwrap_or_default() as usize
        };

        Self(states.iter().map(|s| (s.clone(), region(s))).collect())
    }
}

impl Regions<State> for RegionMap {
    fn region(&self, state: &State) -> usize {
        self.0.get(state).copied().unwrap_or(usize::MAX)
    }
}

/// The abstract graph.
enum Kind {
    /// Square clusters of a grid.
    Clusters(hs::Hierarchy<GridCell, Octile, GridClusters>),
    /// Regions of any graph.
    Regions {
        /// The abstract graph.
        hierarchy: hs::Hierarchy<State, Cost, RegionMap>,
        /// Estimates the cost between two states.
        distance: Distance,
    },
}

/// See [`heuristic_search::Hierarchy`]. Owns its graph.
#[wasm_bindgen]
pub struct Hierarchy {
    /// The graph; a copy of the explored part if its edges come from functions.
    graph: AnyGraph,
    /// The abstract graph.
    kind: Kind,
    /// Where the errors of callbacks go.
    failure: Failure,
}

#[wasm_bindgen]
impl Hierarchy {
    /// Builds the abstract graph for `{ graph, clusterSize }` or
    /// `{ graph, regions, distance, states }`.
    ///
    /// # Errors
    ///
    /// Returns an `Error` if a field does not fit, or the error of a callback.
    #[wasm_bindgen(constructor)]
    pub fn new(settings: &JsValue) -> Result<Self, JsValue> {
        let failure = Failure::default();
        let known = ["graph", "clusterSize", "regions", "distance", "states"];
        let fields = Fields::new("settings", settings, &[&known])?;
        let graph = AnyGraph::read(&fields.require("graph")?, &failure)?;
        let size = fields.size("clusterSize", 1)?;
        let regions = fields.callback("regions", &failure)?;
        let (graph, kind) = match (graph, size, regions) {
            (AnyGraph::Grid(grid), Some(size), None) => {
                let kind = clusters(&fields, &grid, size)?;

                (AnyGraph::Grid(grid), kind)
            }
            (graph, None, Some(regions)) => by_regions(&fields, graph, &regions, &failure)?,
            (_, Some(_), None) => return Err(error("only a grid has clusters; use regions")),
            _ => return Err(error("use either clusterSize or regions")),
        };
        failure.check()?;

        Ok(Self {
            graph,
            kind,
            failure,
        })
    }

    /// Finds a path for `{ start, starts, goal }`.
    ///
    /// # Errors
    ///
    /// Returns an `Error` for invalid arguments, or the error of a callback.
    pub fn query(&self, query: &JsValue, options: &JsValue) -> Result<JsValue, JsValue> {
        self.failure.check()?;
        let query = Fields::new("query", query, &[&["start", "starts", "goal"]])?;
        let limit = Fields::new("options", options, &[&LIMITS])?.limit(&self.failure)?;
        let starts = ends(&query, &self.graph, "start", "starts")?
            .ok_or_else(|| error("invalid query: missing field `start` or `starts`"))?;
        let goal = self.graph.state("goal", &query.require("goal")?)?;
        let result = match (&self.kind, &self.graph) {
            (Kind::Clusters(hierarchy), AnyGraph::Grid(grid)) => {
                in_clusters(grid, hierarchy, &starts, &goal, limit)
            }
            (Kind::Clusters(_), _) => return Err(error("only a grid has clusters")),
            (
                Kind::Regions {
                    hierarchy,
                    distance,
                },
                graph,
            ) => hierarchical_a_star_multi(graph, hierarchy, starts, goal, distance, limit),
        };
        self.failure.check()?;

        write(&output::search(&result))
    }
}

/// Builds the clusters of a grid.
fn clusters(fields: &Fields, grid: &Grid, size: usize) -> Result<Kind, JsValue> {
    if fields.get("distance")?.is_some() || fields.get("states")?.is_some() {
        return Err(error("distance and states belong to regions"));
    }

    Ok(Kind::Clusters(hs::Hierarchy::grid(grid, size)))
}

/// Builds the abstract graph over the regions that a function names.
fn by_regions(
    fields: &Fields,
    graph: AnyGraph,
    regions: &Callback,
    failure: &Failure,
) -> Result<(AnyGraph, Kind), JsValue> {
    let mut states = seeds(fields, &graph)?;
    let estimate = distance(&graph, fields.callback("distance", failure)?);
    // The hierarchy panics if an edge it was built from is gone later. Functions can change
    // their mind, so it works on a copy.
    let graph = if graph.vertex_count().is_none() {
        states = graph.explore(states);
        graph.table(&states)
    } else {
        graph
    };
    let regions = RegionMap::new(regions, &states);

    let kind = Kind::Regions {
        hierarchy: hs::Hierarchy::new(&graph, regions, states, &estimate),
        distance: estimate,
    };

    Ok((graph, kind))
}

/// Finds a path over the clusters of a grid.
#[must_use]
pub fn in_clusters(
    grid: &Grid,
    hierarchy: &hs::Hierarchy<GridCell, Octile, GridClusters>,
    starts: &[State],
    goal: &State,
    limit: Limit,
) -> AnyResult {
    let cell = |state: &State| match state {
        State::Id(id) => grid.cell(*id),
        State::Json(_) => (usize::MAX, usize::MAX),
    };
    let distance = |a: &GridCell, b: &GridCell| Octile::between(*a, *b);
    let result = hierarchical_a_star_multi(
        &EightConnected(grid),
        hierarchy,
        starts.iter().map(cell),
        cell(goal),
        distance,
        limit,
    );

    output::octile(grid, result)
}
