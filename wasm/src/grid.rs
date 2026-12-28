//! The searches that need a grid: jump point search, also for several routes, Theta*, and
//! Field D*.

use heuristic_search::{
    self as hs, CostGrid, FieldDStar, GridCell, NonNegF64, SearchResult, UniformGrid,
};
use serde_json::json;
use wasm_bindgen::prelude::*;

use crate::bridge::{Limit, error, read, write};
use crate::callback::{Failure, cost};
use crate::fields::{Fields, LIMITS};
use crate::graph::{AnyGraph, Grid, cell_cost};
use crate::output;
use crate::problem::Problem;
use crate::search::Run;
use crate::state::{Cost, State};

/// The result of an any-angle search in cells.
type AnyAngle = SearchResult<GridCell, (), Cost>;

/// The parts of a problem on a grid with one goal.
struct GridProblem<'a> {
    /// The grid.
    grid: &'a Grid,
    /// The cells to start from.
    starts: Vec<GridCell>,
    /// The cell to reach.
    goal: GridCell,
}

impl<'a> GridProblem<'a> {
    /// Takes `problem` apart.
    fn new(problem: &'a Problem) -> Result<Self, JsValue> {
        let AnyGraph::Grid(grid) = &problem.graph else {
            return Err(error("invalid graph: this search needs a grid"));
        };
        let cells = |states: &[State]| -> Vec<GridCell> {
            states
                .iter()
                .filter_map(|state| match state {
                    State::Id(id) => Some(grid.cell(*id)),
                    State::Json(_) => None,
                })
                .collect()
        };
        let [goal] = cells(&problem.goals.states()?)[..] else {
            return Err(error("invalid problem: this search needs exactly one goal"));
        };

        Ok(Self {
            grid,
            starts: cells(&problem.starts),
            goal,
        })
    }
}

/// See [`heuristic_search::jps`].
///
/// # Errors
///
/// Returns an `Error` for invalid arguments.
#[wasm_bindgen]
pub fn jps(problem: &JsValue, options: &JsValue) -> Result<JsValue, JsValue> {
    let run = Run::new(problem, options, &[])?;
    let GridProblem { grid, starts, goal } = GridProblem::new(&run.problem)?;
    let result = hs::jps_multi(grid, starts, goal, run.limit.clone());

    run.finish(&output::octile(grid, result))
}

/// See [`heuristic_search::JpsRoutes`]. Owns its grid.
#[wasm_bindgen]
pub struct JpsRoutes {
    /// The grid, to turn cells into ids. The search has its own copy.
    grid: Grid,
    /// The search.
    search: hs::JpsRoutes<Grid>,
}

#[wasm_bindgen]
impl JpsRoutes {
    /// Prepares a search on a grid with one goal.
    ///
    /// # Errors
    ///
    /// Returns an `Error` for invalid arguments.
    #[wasm_bindgen(constructor)]
    pub fn new(problem: &JsValue) -> Result<Self, JsValue> {
        let problem = Problem::read(problem, &Failure::default())?;
        let GridProblem { grid, starts, goal } = GridProblem::new(&problem)?;

        Ok(Self {
            grid: grid.clone(),
            search: hs::JpsRoutes::new_multi(grid.clone(), starts, goal),
        })
    }

    /// See [`heuristic_search::JpsRoutes::next_route`].
    ///
    /// # Errors
    ///
    /// Returns an `Error` for invalid options.
    #[wasm_bindgen(js_name = nextRoute)]
    pub fn next_route(&mut self, options: &JsValue) -> Result<JsValue, JsValue> {
        let limit = Fields::new("options", options, &[&LIMITS])?.limit(&Failure::default())?;
        let result = self.search.next_route(limit);

        write(&output::search(&output::octile(&self.grid, result)))
    }

    /// The counters of every call so far.
    ///
    /// # Errors
    ///
    /// Never.
    #[wasm_bindgen(getter)]
    pub fn stats(&self) -> Result<JsValue, JsValue> {
        write(&output::stats(self.search.stats()))
    }
}

/// See [`heuristic_search::theta_star`].
///
/// # Errors
///
/// Returns an `Error` for invalid arguments.
#[wasm_bindgen(js_name = thetaStar)]
pub fn theta_star(problem: &JsValue, options: &JsValue) -> Result<JsValue, JsValue> {
    any_angle(problem, options, |grid, starts, goal, limit| {
        hs::theta_star_multi(grid, starts, goal, limit)
    })
}

/// See [`heuristic_search::lazy_theta_star`].
///
/// # Errors
///
/// Returns an `Error` for invalid arguments.
#[wasm_bindgen(js_name = lazyThetaStar)]
pub fn lazy_theta_star(problem: &JsValue, options: &JsValue) -> Result<JsValue, JsValue> {
    any_angle(problem, options, |grid, starts, goal, limit| {
        hs::lazy_theta_star_multi(grid, starts, goal, limit)
    })
}

/// Runs the any-angle search `search`.
fn any_angle(
    problem: &JsValue,
    options: &JsValue,
    search: impl FnOnce(&Grid, Vec<GridCell>, GridCell, Limit) -> AnyAngle,
) -> Result<JsValue, JsValue> {
    let run = Run::new(problem, options, &[])?;
    let GridProblem { grid, starts, goal } = GridProblem::new(&run.problem)?;
    let result = search(grid, starts, goal, run.limit.clone());

    write(&output::search(&output::any_angle(grid, result)))
}

/// See [`heuristic_search::FieldDStar`]. Owns its grid.
#[wasm_bindgen(js_name = FieldDStar)]
pub struct FieldPlanner {
    /// The grid with the current costs.
    grid: Grid,
    /// The planner.
    planner: FieldDStar,
    /// The lower bound on the cost of every cell, now and later.
    min_cost: Cost,
}

#[wasm_bindgen(js_class = FieldDStar)]
impl FieldPlanner {
    /// Prepares a search on `{ rows, costs, start, goal, minCost }`.
    ///
    /// # Errors
    ///
    /// Returns an `Error` if a field does not fit.
    #[wasm_bindgen(constructor)]
    pub fn new(problem: &JsValue) -> Result<Self, JsValue> {
        let known = ["rows", "costs", "start", "goal", "minCost"];
        let fields = Fields::new("problem", problem, &[&known])?;
        let rows: Vec<String> = read("rows", &fields.require("rows")?)?;
        let costs: Option<Vec<Vec<Option<f64>>>> = fields.data("costs")?;
        let grid = Grid::new(&rows, costs.as_deref()).map_err(error)?;

        let smallest = grid.min_cost();
        let min_cost = fields.cost("minCost")?.or(smallest).unwrap_or_default();
        if smallest.is_some_and(|smallest| smallest < min_cost) {
            return Err(error("minCost must not exceed the cost of a free cell"));
        }

        let start = corner(&grid, "start", &fields.require("start")?)?;
        let goal = corner(&grid, "goal", &fields.require("goal")?)?;

        Ok(Self {
            planner: FieldDStar::new(&grid, start, goal, min_cost),
            grid,
            min_cost,
        })
    }

    /// See [`FieldDStar::compute`].
    ///
    /// # Errors
    ///
    /// Returns an `Error` for invalid options.
    pub fn compute(&mut self, options: &JsValue) -> Result<JsValue, JsValue> {
        let limit = Fields::new("options", options, &[&LIMITS])?.limit(&Failure::default())?;

        write(&output::search(&self.planner.compute(&self.grid, limit)))
    }

    /// See [`FieldDStar::interpolated_cost`].
    #[wasm_bindgen(js_name = interpolatedCost)]
    #[must_use]
    pub fn interpolated_cost(&self) -> Option<f64> {
        self.planner.interpolated_cost().map(NonNegF64::get)
    }

    /// See [`FieldDStar::move_start`].
    ///
    /// # Errors
    ///
    /// Returns an `Error` if `start` is not a corner of the grid.
    #[wasm_bindgen(js_name = moveStart)]
    pub fn move_start(&mut self, start: &JsValue) -> Result<(), JsValue> {
        self.planner.move_start(corner(&self.grid, "start", start)?);

        Ok(())
    }

    /// Changes the cost of a cell; infinity blocks it. See [`FieldDStar::cell_changed`].
    ///
    /// # Errors
    ///
    /// Returns an `Error` if the cell is off the grid, or the cost not positive or below the
    /// lower bound.
    #[wasm_bindgen(js_name = setCost)]
    pub fn set_cost(&mut self, cell: &JsValue, value: &JsValue) -> Result<(), JsValue> {
        let (x, y): GridCell = read("cell", cell)?;
        if x >= self.grid.width() || y >= self.grid.height() {
            return Err(error(format!("cell [{x}, {y}] is off the grid")));
        }

        let value = cost(value).map_err(|message| error(format!("invalid cost: {message}")))?;
        let value = if value.get().is_finite() {
            Some(cell_cost(Some(value.get())).map_err(error)?)
        } else {
            None
        };
        if value.is_some_and(|value| value < self.min_cost) {
            return Err(error(format!(
                "the cost is below minCost, which is {}",
                self.min_cost
            )));
        }

        self.grid.set((x, y), value);
        self.planner.cell_changed(&self.grid, x, y);

        Ok(())
    }

    /// The cost of a cell; infinite if it is blocked or off the grid.
    ///
    /// # Errors
    ///
    /// Returns an `Error` if `cell` is not a pair of numbers.
    pub fn cost(&self, cell: &JsValue) -> Result<f64, JsValue> {
        let (x, y): GridCell = read("cell", cell)?;
        let on_grid = x < self.grid.width() && y < self.grid.height();

        Ok(if on_grid {
            self.grid.cell_cost(x, y).get()
        } else {
            f64::INFINITY
        })
    }

    /// The corner the path starts from.
    ///
    /// # Errors
    ///
    /// Never.
    #[wasm_bindgen(getter)]
    pub fn start(&self) -> Result<JsValue, JsValue> {
        write(&json!(self.planner.start()))
    }

    /// The corner the path leads to.
    ///
    /// # Errors
    ///
    /// Never.
    #[wasm_bindgen(getter)]
    pub fn goal(&self) -> Result<JsValue, JsValue> {
        write(&json!(self.planner.goal()))
    }

    /// The counters of every computation so far.
    ///
    /// # Errors
    ///
    /// Never.
    #[wasm_bindgen(getter)]
    pub fn stats(&self) -> Result<JsValue, JsValue> {
        write(&output::stats(self.planner.stats()))
    }
}

/// Reads a corner `[x, y]` of the cells of `grid`.
fn corner(grid: &Grid, name: &str, value: &JsValue) -> Result<GridCell, JsValue> {
    let (x, y): GridCell = read(name, value)?;
    if x > grid.width() || y > grid.height() {
        return Err(error(format!(
            "{name} [{x}, {y}] is not a corner of the grid"
        )));
    }

    Ok((x, y))
}
