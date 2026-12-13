//! The graphs JavaScript can pass: [`GraphInput`], the JSON form of those that are data, and
//! [`AnyGraph`], the checked graph that the searches run on.

use std::collections::{HashMap, HashSet};

use heuristic_search::{
    CostGrid, EightConnected, GridCell, LineOfSight, Octile, Predecessors, Successors, UniformGrid,
};
use js_sys::{Array, Reflect};
use serde::Deserialize;
use wasm_bindgen::{JsCast, JsValue};

use crate::bridge::{error, read};
use crate::callback::{Callback, Failure, MAX_COST, finite_cost};
use crate::fields::Fields;
use crate::state::{Action, Cost, State};

/// The JSON form of a graph. Not checked yet.
#[derive(Debug, Clone, Deserialize)]
#[serde(
    tag = "type",
    rename_all = "camelCase",
    rename_all_fields = "camelCase",
    deny_unknown_fields
)]
pub enum GraphInput {
    /// An 8-connected grid.
    Grid {
        /// The rows from top to bottom: `.` is free, `@` is blocked.
        rows: Vec<String>,
    },
    /// Explicit edges.
    Edges {
        /// The number of vertices.
        vertex_count: u32,
        /// The edges `[from, to, cost]`. JSON has `null` for a cost that is not finite.
        edges: Vec<(u32, u32, Option<f64>)>,
        /// `false` if every edge goes both ways.
        directed: bool,
    },
}

/// A checked graph of any kind.
#[derive(Debug, Clone)]
pub enum AnyGraph {
    /// From [`GraphInput::Grid`].
    Grid(Grid),
    /// From [`GraphInput::Edges`].
    Edges(EdgeList),
    /// JavaScript functions.
    Implicit(Implicit),
    /// The explored part of a graph of JavaScript functions.
    Table(HashMap<State, Vec<(Action, State, Cost)>>),
}

impl AnyGraph {
    /// Reads a graph. Errors of its functions go to `failure`.
    ///
    /// # Errors
    ///
    /// Returns an `Error` if the graph is invalid.
    pub fn read(value: &JsValue, failure: &Failure) -> Result<Self, JsValue> {
        let kind = Reflect::get(value, &"type".into())
            .map_err(|_| error("invalid graph: expected an object"))?;
        if kind.as_string().as_deref() == Some("implicit") {
            return Implicit::read(value, failure).map(Self::Implicit);
        }

        Self::try_from(read::<GraphInput>("graph", value)?).map_err(error)
    }

    /// The number of vertices of a graph that is data.
    #[must_use]
    pub fn vertex_count(&self) -> Option<u32> {
        match self {
            Self::Grid(grid) => Some(grid.vertex_count()),
            Self::Edges(list) => Some(list.vertex_count()),
            Self::Implicit(_) | Self::Table(_) => None,
        }
    }

    /// Checks that `state` is a vertex if the graph is data.
    ///
    /// # Errors
    ///
    /// Returns an `Error` that names the state otherwise.
    pub fn check(&self, name: &str, state: State) -> Result<State, JsValue> {
        match (self.vertex_count(), &state) {
            (Some(count), State::Id(id)) if *id < count => Ok(state),
            (None, _) => Ok(state),
            (Some(count), _) => Err(error(format!(
                "invalid {name}: {} is not a vertex of the graph, which has {count}",
                state.to_value()
            ))),
        }
    }

    /// Reads a state and checks it.
    ///
    /// # Errors
    ///
    /// Returns an `Error` if `value` is no state of this graph.
    pub fn state(&self, name: &str, value: &JsValue) -> Result<State, JsValue> {
        self.check(name, State::read(name, value)?)
    }

    /// Reads a list of states and checks them.
    ///
    /// # Errors
    ///
    /// Returns an `Error` if `value` is not an array of states of this graph.
    pub fn states(&self, name: &str, value: &JsValue) -> Result<Vec<State>, JsValue> {
        value
            .dyn_ref::<Array>()
            .ok_or_else(|| error(format!("{name} must be an array")))?
            .iter()
            .map(|state| self.state(name, &state))
            .collect()
    }

    /// Fails if the graph cannot list predecessors.
    ///
    /// # Errors
    ///
    /// Returns an `Error` if the function for them is missing.
    pub fn need_predecessors(&self) -> Result<(), JsValue> {
        match self {
            Self::Implicit(Implicit {
                predecessors: None, ..
            }) => Err(error("invalid graph: this needs the function predecessors")),
            _ => Ok(()),
        }
    }

    /// Every state reachable from `seeds`, in the order of a breadth-first search.
    #[must_use]
    pub fn explore(&self, seeds: Vec<State>) -> Vec<State> {
        let mut known: HashSet<State> = HashSet::new();
        let mut states: Vec<State> = Vec::new();
        let mut add = |state: State, states: &mut Vec<State>| {
            if known.insert(state.clone()) {
                states.push(state);
            }
        };
        for seed in seeds {
            add(seed, &mut states);
        }

        let mut next = 0;
        while next < states.len() {
            let state = states[next].clone();
            self.successors(&state, |_, to, _| add(to, &mut states));
            next += 1;
        }

        states
    }

    /// Copies the edges out of `states`.
    #[must_use]
    pub fn table(&self, states: &[State]) -> Self {
        let edges = |state: &State| {
            let mut edges = Vec::new();
            self.successors(state, |action, to, cost| edges.push((action, to, cost)));

            edges
        };

        Self::Table(
            states
                .iter()
                .map(|state| (state.clone(), edges(state)))
                .collect(),
        )
    }
}

impl TryFrom<GraphInput> for AnyGraph {
    type Error = String;

    fn try_from(input: GraphInput) -> Result<Self, String> {
        match input {
            GraphInput::Grid { rows } => Grid::new(&rows, None).map(Self::Grid),
            GraphInput::Edges {
                vertex_count,
                edges,
                directed,
            } => EdgeList::new(vertex_count, edges, directed).map(Self::Edges),
        }
    }
}

impl Successors for AnyGraph {
    type State = State;
    type Action = Action;
    type Cost = Cost;

    fn successors(&self, state: &State, mut emit: impl FnMut(Action, State, Cost)) {
        match (self, state) {
            (Self::Grid(grid), State::Id(id)) => {
                EightConnected(grid).successors(&grid.cell(*id), |step, to, cost| {
                    emit(Action::Step(step), grid.state(to), octile_cost(cost));
                });
            }
            (Self::Edges(list), State::Id(id)) => emit_edges(&list.out, *id, emit),
            (Self::Implicit(graph), _) => Implicit::edges(&graph.successors, state, emit),
            (Self::Table(table), _) => {
                for (action, to, cost) in table.get(state).into_iter().flatten() {
                    emit(action.clone(), to.clone(), *cost);
                }
            }
            (Self::Grid(_) | Self::Edges(_), State::Json(_)) => {}
        }
    }
}

impl Predecessors for AnyGraph {
    type Node = State;
    type Action = Action;
    type Cost = Cost;

    fn predecessors(&self, node: &State, mut emit: impl FnMut(Action, State, Cost)) {
        match (self, node) {
            (Self::Grid(grid), State::Id(id)) => {
                EightConnected(grid).predecessors(&grid.cell(*id), |step, from, cost| {
                    emit(Action::Step(step), grid.state(from), octile_cost(cost));
                });
            }
            (Self::Edges(list), State::Id(id)) => emit_edges(&list.into, *id, emit),
            (Self::Implicit(graph), _) => {
                if let Some(predecessors) = &graph.predecessors {
                    Implicit::edges(predecessors, node, emit);
                }
            }
            (Self::Table(_), _) | (Self::Grid(_) | Self::Edges(_), State::Json(_)) => {}
        }
    }
}

/// An octile cost as a number.
///
/// # Panics
///
/// Never: the number is not negative.
#[must_use]
pub fn octile_cost(cost: Octile) -> Cost {
    Cost::new(cost.to_f64()).expect("counts are not negative")
}

/// A grid whose cells have the ids `y * width + x`.
#[derive(Debug, Clone)]
pub struct Grid {
    /// The number of columns.
    width: u32,
    /// The number of rows.
    height: u32,
    /// The cost per length of each cell, row by row; `None` if it is blocked.
    cells: Vec<Option<Cost>>,
}

impl Grid {
    /// Checks `rows` and parses them. `costs` are the costs of the cells, row by row; without
    /// them every cell costs 1.
    ///
    /// # Errors
    ///
    /// Returns a message if the rows are empty, differ in length, have an unknown character
    /// or too many cells, or if `costs` has another shape or a free cell without a positive
    /// cost.
    pub fn new(rows: &[String], costs: Option<&[Vec<Option<f64>>]>) -> Result<Self, String> {
        let width = rows.first().map_or(0, |row| row.chars().count());
        if width == 0 {
            return Err("a grid needs at least one cell".into());
        }
        if costs.is_some_and(|costs| costs.len() != rows.len()) {
            return Err("costs must have as many rows as the grid".into());
        }

        let mut cells = Vec::new();
        for (y, row) in rows.iter().enumerate() {
            let costs = costs.map(|costs| costs[y].as_slice());
            let count = row.chars().count();
            if count != width || costs.is_some_and(|costs| costs.len() != width) {
                return Err(format!(
                    "grid row {y} must have {width} cells, like the first one"
                ));
            }
            for (x, cell) in row.chars().enumerate() {
                cells.push(match cell {
                    '.' => Some(cell_cost(costs.map_or(Some(1.0), |costs| costs[x]))?),
                    '@' => None,
                    _ => {
                        return Err(format!(
                            "grid row {y} has the unknown cell {cell:?}; use '.' and '@'"
                        ));
                    }
                });
            }
        }

        let size = |n: usize| u32::try_from(n).map_err(|_| "the grid is too large".to_owned());
        size(cells.len())?;

        Ok(Self {
            width: size(width)?,
            height: size(rows.len())?,
            cells,
        })
    }

    /// The number of cells, blocked ones included.
    ///
    /// # Panics
    ///
    /// Never: the constructor checks that it fits.
    #[must_use]
    pub fn vertex_count(&self) -> u32 {
        self.width * self.height
    }

    /// The cell with `id`.
    #[must_use]
    pub fn cell(&self, id: u32) -> GridCell {
        ((id % self.width) as usize, (id / self.width) as usize)
    }

    /// The id of a cell on the grid.
    ///
    /// # Panics
    ///
    /// Never for a cell on the grid, whose id fits.
    #[must_use]
    pub fn state(&self, (x, y): GridCell) -> State {
        State::Id(u32::try_from(y * self.width as usize + x).expect("ids of cells fit"))
    }

    /// Sets the cost of a cell on the grid; `None` blocks it.
    pub fn set(&mut self, (x, y): GridCell, cost: Option<Cost>) {
        self.cells[y * self.width as usize + x] = cost;
    }

    /// The smallest cost of a free cell.
    #[must_use]
    pub fn min_cost(&self) -> Option<Cost> {
        self.cells.iter().flatten().min().copied()
    }
}

/// Checks the cost of a free cell.
///
/// # Errors
///
/// Returns a message if it is not positive or above [`MAX_COST`].
pub fn cell_cost(cost: Option<f64>) -> Result<Cost, String> {
    positive(cost)
        .ok_or_else(|| format!("the cost of a free cell must be above 0 and at most {MAX_COST:e}"))
}

/// A positive cost up to [`MAX_COST`].
fn positive(cost: Option<f64>) -> Option<Cost> {
    cost.filter(|cost| *cost <= MAX_COST && *cost > 0.0)
        .and_then(Cost::new)
}

impl UniformGrid for Grid {
    fn width(&self) -> usize {
        self.width as usize
    }

    fn height(&self) -> usize {
        self.height as usize
    }

    fn is_passable(&self, x: usize, y: usize) -> bool {
        self.cells[y * self.width as usize + x].is_some()
    }
}

impl LineOfSight for Grid {}

impl CostGrid for Grid {
    fn cell_cost(&self, x: usize, y: usize) -> Cost {
        self.cells[y * self.width as usize + x].unwrap_or(Cost::INFINITY)
    }
}

/// The most vertices of an [`EdgeList`]: more would not fit into the memory of the module.
const MAX_VERTICES: u32 = 1 << 26;

/// One end of an edge.
#[derive(Debug, Clone, Copy)]
struct Edge {
    /// The index of the edge in the list.
    index: u32,
    /// The vertex at the other end.
    other: u32,
    /// The cost.
    cost: Cost,
}

/// A graph given by its edges.
#[derive(Debug, Clone)]
pub struct EdgeList {
    /// The edges out of each vertex.
    out: Vec<Vec<Edge>>,
    /// The edges into each vertex.
    into: Vec<Vec<Edge>>,
    /// The index of the next new edge.
    next: u32,
    /// Whether the edges go one way only.
    directed: bool,
}

impl EdgeList {
    /// Checks the edges and sorts them by vertex.
    fn new(
        count: u32,
        edges: Vec<(u32, u32, Option<f64>)>,
        directed: bool,
    ) -> Result<Self, String> {
        if count > MAX_VERTICES {
            return Err(format!("a graph can have at most {MAX_VERTICES} vertices"));
        }

        let mut list = Self {
            out: vec![Vec::new(); count as usize],
            into: vec![Vec::new(); count as usize],
            next: 0,
            directed,
        };
        for (from, to, cost) in edges {
            if from >= count || to >= count {
                return Err(format!(
                    "edge [{from}, {to}] names a vertex outside 0..{count}"
                ));
            }

            let cost = cost
                .filter(|&cost| cost <= MAX_COST)
                .and_then(Cost::new)
                .ok_or_else(|| {
                    format!("edge [{from}, {to}] needs a cost from 0 to {MAX_COST:e}")
                })?;
            list.add(from, to, cost);
        }

        Ok(list)
    }

    /// The number of vertices.
    ///
    /// # Panics
    ///
    /// Never: the count came from a `u32`.
    #[must_use]
    pub fn vertex_count(&self) -> u32 {
        u32::try_from(self.out.len()).expect("the count came from a u32")
    }

    /// Returns `true` if the edges go one way only.
    #[must_use]
    pub fn is_directed(&self) -> bool {
        self.directed
    }

    /// Returns `true` if an edge costs nothing.
    #[must_use]
    pub fn has_free_edge(&self) -> bool {
        self.out.iter().flatten().any(|edge| edge.cost.get() == 0.0)
    }

    /// Adds an edge with the next index, in both directions if the graph is undirected.
    fn add(&mut self, from: u32, to: u32, cost: Cost) {
        let index = self.next;
        self.next += 1;
        self.add_one_way(index, from, to, cost);
        if !self.directed && from != to {
            self.add_one_way(index, to, from, cost);
        }
    }

    /// Adds the edge `index` in one direction.
    fn add_one_way(&mut self, index: u32, from: u32, to: u32, cost: Cost) {
        self.out[from as usize].push(Edge {
            index,
            other: to,
            cost,
        });
        self.into[to as usize].push(Edge {
            index,
            other: from,
            cost,
        });
    }

    /// Replaces every edge between two vertices by one with `cost`, or by none.
    pub fn set(&mut self, from: u32, to: u32, cost: Option<Cost>) {
        self.remove(from, to);
        if !self.directed {
            self.remove(to, from);
        }
        if let Some(cost) = cost {
            self.add(from, to, cost);
        }
    }

    /// Removes the edges in one direction.
    fn remove(&mut self, from: u32, to: u32) {
        self.out[from as usize].retain(|edge| edge.other != to);
        self.into[to as usize].retain(|edge| edge.other != from);
    }
}

/// Emits the edges of vertex `id` in `lists`.
fn emit_edges(lists: &[Vec<Edge>], id: u32, mut emit: impl FnMut(Action, State, Cost)) {
    for edge in lists.get(id as usize).into_iter().flatten() {
        emit(Action::Edge(edge.index), State::Id(edge.other), edge.cost);
    }
}

/// A graph whose edges come from JavaScript functions.
#[derive(Debug, Clone)]
pub struct Implicit {
    /// Returns the edges out of a state.
    successors: Callback,
    /// Returns the edges into a state.
    predecessors: Option<Callback>,
}

impl Implicit {
    /// Reads the functions.
    fn read(value: &JsValue, failure: &Failure) -> Result<Self, JsValue> {
        let fields = Fields::new("graph", value, &[&["type", "successors", "predecessors"]])?;

        Ok(Self {
            successors: Callback::new("successors", &fields.require("successors")?, failure)?,
            predecessors: fields.callback("predecessors", failure)?,
        })
    }

    /// Emits the edges that `function` returns for `state`.
    fn edges(function: &Callback, state: &State, mut emit: impl FnMut(Action, State, Cost)) {
        let edges = function.call(&[state.to_js()], |value| {
            value
                .dyn_ref::<Array>()
                .ok_or("expected an array of edges")?
                .iter()
                .map(|edge| edge_of(&edge))
                .collect::<Result<Vec<_>, String>>()
        });
        for (action, to, cost) in edges.into_iter().flatten() {
            emit(action, to, cost);
        }
    }
}

/// Reads an edge `{ action, state, cost }` of an implicit graph.
fn edge_of(edge: &JsValue) -> Result<(Action, State, Cost), String> {
    let field = |key: &str| {
        Reflect::get(edge, &key.into())
            .map_err(|_| "expected edges { state, cost, action }".to_owned())
    };
    let in_field = |key: &str, message: String| format!("{key} of an edge: {message}");

    Ok((
        Action::new(&field("action")?).map_err(|m| in_field("action", m))?,
        State::new(&field("state")?).map_err(|m| in_field("state", m))?,
        finite_cost(&field("cost")?).map_err(|m| in_field("cost", m))?,
    ))
}
