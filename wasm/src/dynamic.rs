//! Planning while edge costs change: the classes `LpaStar`, `DStarLite`, `AdStar` and
//! `RealTimeDStar`.
//!
//! Each planner owns its graph, which is data. A method changes the graph and tells the
//! planner, so the two always agree.

use heuristic_search::{
    self as hs, AgentStep, DynamicGraph, GridCell, Predecessors, SearchResult, Stats, Successors,
    UniformGrid, Weight,
};
use wasm_bindgen::prelude::*;

use crate::bridge::{Limit, error, write};
use crate::callback::{Failure, cost};
use crate::fields::{Fields, LIMITS, weight_from_one, whole};
use crate::graph::AnyGraph;
use crate::heuristic::{Distance, distance};
use crate::output;
use crate::problem::ends;
use crate::state::{Cost, State};

/// An [`AnyGraph`] that is data, without labels on its edges.
#[derive(Debug, Clone)]
pub struct Changing(AnyGraph);

impl DynamicGraph for Changing {
    type Vertex = State;
    type Cost = Cost;

    fn successors(&self, vertex: &State, mut emit: impl FnMut(State, Cost)) {
        Successors::successors(&self.0, vertex, |_, to, cost| emit(to, cost));
    }

    fn predecessors(&self, vertex: &State, mut emit: impl FnMut(State, Cost)) {
        Predecessors::predecessors(&self.0, vertex, |_, from, cost| emit(from, cost));
    }
}

/// An edge whose cost changed.
type Changed = (State, State);

impl Changing {
    /// Wraps `graph`.
    ///
    /// # Errors
    ///
    /// Returns an `Error` if its edges come from functions or cost nothing.
    pub fn new(graph: AnyGraph) -> Result<Self, JsValue> {
        match &graph {
            AnyGraph::Implicit(_) | AnyGraph::Table(_) => Err(error(
                "invalid graph: this needs a graph of type grid or edges",
            )),
            AnyGraph::Edges(list) if list.has_free_edge() => {
                Err(error("invalid graph: this needs costs above 0"))
            }
            _ => Ok(Self(graph)),
        }
    }

    /// Changes the cost of the edges from `from` to `to`; infinity removes them.
    ///
    /// # Errors
    ///
    /// Returns an `Error` if the graph is a grid or an argument does not fit.
    pub fn set_cost(
        &mut self,
        from: &JsValue,
        to: &JsValue,
        value: &JsValue,
    ) -> Result<Vec<Changed>, JsValue> {
        let from = self.0.state("from", from)?;
        let to = self.0.state("to", to)?;
        let (AnyGraph::Edges(list), State::Id(a), State::Id(b)) = (&mut self.0, &from, &to) else {
            return Err(error("only a graph of type edges has costs; use setFree"));
        };

        let value = cost(value)
            .ok()
            .filter(|cost| cost.get() > 0.0)
            .ok_or_else(|| error("the cost must be a number above 0"))?;
        list.set(*a, *b, Some(value).filter(|cost| cost.get().is_finite()));

        let back = (to.clone(), from.clone());
        let mut changed = vec![(from, to)];
        if !list.is_directed() {
            changed.push(back);
        }

        Ok(changed)
    }

    /// Frees or blocks a cell of a grid.
    ///
    /// # Errors
    ///
    /// Returns an `Error` if the graph is no grid or has no such cell.
    pub fn set_free(&mut self, cell: &JsValue, free: bool) -> Result<Vec<Changed>, JsValue> {
        let state = self.0.state("cell", cell)?;
        let (AnyGraph::Grid(grid), State::Id(id)) = (&mut self.0, state) else {
            return Err(error("only a grid has free cells; use setCost"));
        };

        let (x, y) = grid.cell(id);
        let one = Cost::new(1.0).filter(|_| free);
        grid.set((x, y), one);

        // The moves from or to the cell, and the diagonal moves past its corners.
        let around = |center: usize, size: usize| center.saturating_sub(1)..size.min(center + 2);
        let cells: Vec<GridCell> = around(y, grid.height())
            .flat_map(|y| around(x, grid.width()).map(move |x| (x, y)))
            .collect();
        let touches = |a: &GridCell, b: &GridCell| {
            let (dx, dy) = (a.0.abs_diff(b.0), a.1.abs_diff(b.1));

            dx.max(dy) == 1 && (*a == (x, y) || *b == (x, y) || dx == dy)
        };

        Ok(cells
            .iter()
            .flat_map(|a| cells.iter().map(move |b| (a, b)))
            .filter(|(a, b)| touches(a, b))
            .map(|(a, b)| (grid.state(*a), grid.state(*b)))
            .collect())
    }
}

/// What the planners that repair their search tree have in common.
trait Repair {
    /// Repairs the tree and returns a path.
    fn compute(&mut self, graph: &Changing, limit: Limit) -> SearchResult<State, (), Cost>;

    /// Notes a changed edge.
    fn edge_changed(&mut self, graph: &Changing, edge: &Changed);

    /// The counters of every computation.
    fn stats(&self) -> Stats;

    /// Moves the start. `false` if this planner cannot.
    fn move_start(&mut self, _start: State) -> bool {
        false
    }

    /// Changes the weight, if this planner has one.
    fn set_weight(&mut self, _weight: Weight) {}
}

/// Implements [`Repair`] for a planner of the crate, with its `$extra` methods.
macro_rules! repair {
    ($planner:ident $(, $extra:item)*) => {
        impl Repair for hs::$planner<State, Cost, Distance> {
            fn compute(&mut self, graph: &Changing, limit: Limit) -> SearchResult<State, (), Cost> {
                self.compute(graph, limit)
            }

            fn edge_changed(&mut self, graph: &Changing, (from, to): &Changed) {
                self.edge_changed(graph, from, to);
            }

            fn stats(&self) -> Stats {
                self.stats()
            }

            $($extra)*
        }
    };
}

repair!(LpaStar);
repair!(LpaStarMulti);
repair!(
    DStarLite,
    fn move_start(&mut self, start: State) -> bool {
        self.move_start(start);

        true
    }
);
repair!(DStarLiteMulti);
repair!(
    AdStar,
    fn move_start(&mut self, start: State) -> bool {
        self.move_start(start);

        true
    },
    fn set_weight(&mut self, weight: Weight) {
        self.set_weight(weight);
    }
);
repair!(
    AdStarMulti,
    fn set_weight(&mut self, weight: Weight) {
        self.set_weight(weight);
    }
);

/// What a planner is made of.
struct Parts {
    /// The graph.
    graph: Changing,
    /// The starts.
    starts: Vec<State>,
    /// The goal.
    goal: State,
    /// Estimates the cost between two vertices.
    distance: Distance,
    /// Where the errors of callbacks go.
    failure: Failure,
}

impl Parts {
    /// Reads `{ graph, start, starts, goal, distance }`.
    fn read(problem: &JsValue) -> Result<Self, JsValue> {
        let failure = Failure::default();
        let known = ["graph", "start", "starts", "goal", "distance"];
        let fields = Fields::new("problem", problem, &[&known])?;
        let graph = AnyGraph::read(&fields.require("graph")?, &failure)?;
        let starts = ends(&fields, &graph, "start", "starts")?
            .ok_or_else(|| error("invalid problem: missing field `start` or `starts`"))?;
        let goal = graph.state("goal", &fields.require("goal")?)?;
        let distance = distance(&graph, fields.callback("distance", &failure)?);

        Ok(Self {
            graph: Changing::new(graph)?,
            starts,
            goal,
            distance,
            failure,
        })
    }
}

/// A planner of any kind with its graph.
struct Planner {
    /// The graph with the current costs.
    graph: Changing,
    /// The planner.
    search: Box<dyn Repair>,
    /// Where the errors of callbacks go.
    failure: Failure,
}

impl Planner {
    /// Builds a planner with `one` for a single start, else with `many`.
    fn new(
        problem: &JsValue,
        one: impl FnOnce(&Changing, State, State, Distance) -> Box<dyn Repair>,
        many: impl FnOnce(&Changing, Vec<State>, State, Distance) -> Box<dyn Repair>,
    ) -> Result<Self, JsValue> {
        let Parts {
            graph,
            mut starts,
            goal,
            distance,
            failure,
        } = Parts::read(problem)?;
        let search = match (starts.len(), starts.pop()) {
            (1, Some(start)) => one(&graph, start, goal, distance),
            (_, last) => {
                starts.extend(last);

                many(&graph, starts, goal, distance)
            }
        };
        failure.check()?;

        Ok(Self {
            graph,
            search,
            failure,
        })
    }

    /// Repairs the tree and returns a path.
    fn compute(&mut self, options: &JsValue) -> Result<JsValue, JsValue> {
        self.failure.check()?;
        let limit = Fields::new("options", options, &[&LIMITS])?.limit(&self.failure)?;
        let result = self.search.compute(&self.graph, limit);
        self.failure.check()?;

        write(&output::search(&result))
    }

    /// Changes the cost of an edge.
    fn set_cost(&mut self, from: &JsValue, to: &JsValue, cost: &JsValue) -> Result<(), JsValue> {
        let changed = self.graph.set_cost(from, to, cost)?;

        self.notify(&changed)
    }

    /// Frees or blocks a cell.
    fn set_free(&mut self, cell: &JsValue, free: bool) -> Result<(), JsValue> {
        let changed = self.graph.set_free(cell, free)?;

        self.notify(&changed)
    }

    /// Tells the planner about changed edges.
    fn notify(&mut self, changed: &[Changed]) -> Result<(), JsValue> {
        for edge in changed {
            self.search.edge_changed(&self.graph, edge);
        }

        self.failure.check()
    }

    /// Moves the start.
    fn move_start(&mut self, start: &JsValue) -> Result<(), JsValue> {
        let start = self.graph.0.state("start", start)?;
        if !self.search.move_start(start) {
            return Err(error("a planner with several starts cannot move them"));
        }

        self.failure.check()
    }

    /// The counters of every computation.
    fn stats(&self) -> Result<JsValue, JsValue> {
        write(&output::stats(self.search.stats()))
    }
}

/// Defines the class of a planner. `$extra` are the methods that only it has.
macro_rules! planner_class {
    ($(#[$doc:meta])* $name:ident, { $($extra:tt)* }) => {
        $(#[$doc])*
        #[wasm_bindgen]
        pub struct $name(Planner);

        #[wasm_bindgen]
        impl $name {
            $($extra)*

            /// Repairs the search tree and returns a path for the current costs.
            ///
            /// # Errors
            ///
            /// Returns an `Error` for invalid options, or the error of a callback.
            pub fn compute(&mut self, options: &JsValue) -> Result<JsValue, JsValue> {
                self.0.compute(options)
            }

            /// Changes the cost of the edges between two vertices; infinity removes them.
            ///
            /// # Errors
            ///
            /// Returns an `Error` for invalid arguments, or the error of a callback.
            #[wasm_bindgen(js_name = setCost)]
            pub fn set_cost(
                &mut self,
                from: &JsValue,
                to: &JsValue,
                cost: &JsValue,
            ) -> Result<(), JsValue> {
                self.0.set_cost(from, to, cost)
            }

            /// Frees or blocks a cell of a grid.
            ///
            /// # Errors
            ///
            /// Returns an `Error` for invalid arguments, or the error of a callback.
            #[wasm_bindgen(js_name = setFree)]
            pub fn set_free(&mut self, cell: &JsValue, free: bool) -> Result<(), JsValue> {
                self.0.set_free(cell, free)
            }

            /// The counters of every computation so far.
            ///
            /// # Errors
            ///
            /// Never.
            #[wasm_bindgen(getter)]
            pub fn stats(&self) -> Result<JsValue, JsValue> {
                self.0.stats()
            }
        }
    };
}

planner_class!(
    /// See [`heuristic_search::LpaStar`].
    LpaStar,
    {
        /// Prepares a search for `{ graph, start, starts, goal, distance }`.
        ///
        /// # Errors
        ///
        /// Returns an `Error` if a field does not fit, or the error of a callback.
        #[wasm_bindgen(constructor)]
        pub fn new(problem: &JsValue) -> Result<Self, JsValue> {
            Planner::new(
                problem,
                |g, start, goal, d| Box::new(hs::LpaStar::new(g, start, goal, d)),
                |g, starts, goal, d| Box::new(hs::LpaStarMulti::new(g, starts, goal, d)),
            )
            .map(Self)
        }
    }
);
planner_class!(
    /// See [`heuristic_search::DStarLite`].
    DStarLite,
    {
        /// Prepares a search for `{ graph, start, starts, goal, distance }`.
        ///
        /// # Errors
        ///
        /// Returns an `Error` if a field does not fit, or the error of a callback.
        #[wasm_bindgen(constructor)]
        pub fn new(problem: &JsValue) -> Result<Self, JsValue> {
            Planner::new(
                problem,
                |g, start, goal, d| Box::new(hs::DStarLite::new(g, start, goal, d)),
                |g, starts, goal, d| Box::new(hs::DStarLiteMulti::new(g, starts, goal, d)),
            )
            .map(Self)
        }

        /// Moves the start.
        ///
        /// # Errors
        ///
        /// Returns an `Error` if there are several starts or `start` is no vertex.
        #[wasm_bindgen(js_name = moveStart)]
        pub fn move_start(&mut self, start: &JsValue) -> Result<(), JsValue> {
            self.0.move_start(start)
        }
    }
);
planner_class!(
    /// See [`heuristic_search::AdStar`].
    AdStar,
    {
        /// Prepares a search for `{ graph, start, starts, goal, distance }` with the option
        /// `weight`.
        ///
        /// # Errors
        ///
        /// Returns an `Error` if a field does not fit, or the error of a callback.
        #[wasm_bindgen(constructor)]
        pub fn new(problem: &JsValue, options: &JsValue) -> Result<Self, JsValue> {
            let w =
                Fields::new("options", options, &[&["weight"]])?.require_weight("weight", 1.0)?;

            Planner::new(
                problem,
                |g, start, goal, d| Box::new(hs::AdStar::new(g, start, goal, d, w)),
                |g, starts, goal, d| Box::new(hs::AdStarMulti::new(g, starts, goal, d, w)),
            )
            .map(Self)
        }

        /// Moves the start.
        ///
        /// # Errors
        ///
        /// Returns an `Error` if there are several starts or `start` is no vertex.
        #[wasm_bindgen(js_name = moveStart)]
        pub fn move_start(&mut self, start: &JsValue) -> Result<(), JsValue> {
            self.0.move_start(start)
        }

        /// Changes the weight for the next computations.
        ///
        /// # Errors
        ///
        /// Returns an `Error` if `weight` is no number from 1.
        #[wasm_bindgen(js_name = setWeight)]
        pub fn set_weight(&mut self, weight: &JsValue) -> Result<(), JsValue> {
            self.0.search.set_weight(weight_from_one(weight)?);

            self.0.failure.check()
        }
    }
);

/// See [`heuristic_search::RealTimeDStar`]. Owns its graph.
#[wasm_bindgen]
pub struct RealTimeDStar {
    /// The graph with the current costs.
    graph: Changing,
    /// The agent.
    agent: hs::RealTimeDStar<State, Cost, Distance>,
    /// Where the errors of callbacks go.
    failure: Failure,
}

#[wasm_bindgen]
impl RealTimeDStar {
    /// Places the agent for `{ graph, start, goal, distance }`, with the option `localShare`.
    ///
    /// # Errors
    ///
    /// Returns an `Error` if a field does not fit, or the error of a callback.
    #[wasm_bindgen(constructor)]
    pub fn new(problem: &JsValue, options: &JsValue) -> Result<Self, JsValue> {
        let Parts {
            graph,
            starts,
            goal,
            distance,
            failure,
        } = Parts::read(problem)?;
        let [start] = &starts[..] else {
            return Err(error("invalid problem: the agent has exactly one start"));
        };
        let share = Fields::new("options", options, &[&["localShare"]])?
            .weight("localShare", 0.0, 1.0)?
            .unwrap_or(Weight::new(1, 2));
        let agent = hs::RealTimeDStar::new(&graph, start.clone(), goal, distance, share);
        failure.check()?;

        Ok(Self {
            graph,
            agent,
            failure,
        })
    }

    /// Plans with at most this many expansions and moves at most one edge.
    ///
    /// # Errors
    ///
    /// Returns an `Error` if `expansions` is no whole number from 1, or the error of a
    /// callback.
    pub fn step(&mut self, expansions: &JsValue) -> Result<String, JsValue> {
        self.failure.check()?;
        let expansions = whole(expansions)
            .filter(|&expansions| expansions > 0)
            .ok_or_else(|| error("expansions must be a whole number from 1"))?;
        let step = self.agent.step(&self.graph, expansions as usize);
        self.failure.check()?;

        Ok(step_name(step).to_owned())
    }

    /// Changes the cost of the edges between two vertices; infinity removes them.
    ///
    /// # Errors
    ///
    /// Returns an `Error` for invalid arguments, or the error of a callback.
    #[wasm_bindgen(js_name = setCost)]
    pub fn set_cost(
        &mut self,
        from: &JsValue,
        to: &JsValue,
        cost: &JsValue,
    ) -> Result<(), JsValue> {
        let changed = self.graph.set_cost(from, to, cost)?;

        self.notify(&changed)
    }

    /// Frees or blocks a cell of a grid.
    ///
    /// # Errors
    ///
    /// Returns an `Error` for invalid arguments, or the error of a callback.
    #[wasm_bindgen(js_name = setFree)]
    pub fn set_free(&mut self, cell: &JsValue, free: bool) -> Result<(), JsValue> {
        let changed = self.graph.set_free(cell, free)?;

        self.notify(&changed)
    }

    /// Where the agent is.
    #[wasm_bindgen(getter)]
    #[must_use]
    pub fn position(&self) -> JsValue {
        self.agent.position().to_js()
    }

    /// The counters of every step so far.
    ///
    /// # Errors
    ///
    /// Never.
    #[wasm_bindgen(getter)]
    pub fn stats(&self) -> Result<JsValue, JsValue> {
        write(&output::stats(self.agent.stats()))
    }

    /// Ends the run and reports it as a trial. The object cannot be used afterwards.
    ///
    /// # Errors
    ///
    /// Returns the error of a callback.
    #[wasm_bindgen(js_name = intoTrial)]
    pub fn into_trial(self) -> Result<JsValue, JsValue> {
        self.failure.check()?;

        write(&output::trial(&self.agent.into_trial()))
    }
}

impl RealTimeDStar {
    /// Tells the agent about changed edges.
    fn notify(&mut self, changed: &[Changed]) -> Result<(), JsValue> {
        for (from, to) in changed {
            self.agent.edge_changed(&self.graph, from, to);
        }

        self.failure.check()
    }
}

/// The name of what a step did.
#[must_use]
pub fn step_name(step: AgentStep) -> &'static str {
    match step {
        AgentStep::Arrived => "arrived",
        AgentStep::Informed => "informed",
        AgentStep::Partial => "partial",
        AgentStep::Waiting => "waiting",
    }
}
