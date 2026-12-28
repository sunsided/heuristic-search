//! Multi-Solution Jump Point Search (Sui 2026, arXiv:2612.36028): the cheapest path of every
//! way around the obstacles, cheapest first ([`JpsRoutes`]).
//!
//! Two paths are *homotopic* if one can be deformed into the other without crossing a
//! blocked cell. The pruning rules of JPS keep exactly one path of each homotopy class, and
//! it is a cheapest one of its class. So a search over the jump graph that never merges two
//! paths to the same node, and that goes on after the goal, reports every class once.
//!
//! Such a search opens far more nodes than JPS. The paper bounds it for a given number `k`
//! of routes: `k` expansions of each node are enough. Here the bound grows with the search.
//! While route `i` is wanted, each node is expanded at most `i` times, and further paths to
//! it are *parked*. After route `i`, the cheapest parked path of each node is open again.
//!
//! **Why the routes stay in order.** Take a path `W` to the goal that is cheaper than the
//! route `i` just popped and that was not reported. The part of `W` that the search has
//! built ends at some node. If that part is open, its `f` is at most the cost of `W`, so it
//! would have been popped first. If it is parked, then either a path to that node that is no
//! dearer is open, or `i` such paths were expanded. Each of them, continued like `W`, is a
//! path to the goal that is no dearer than `W` and has fewer edges left to build. By
//! induction the search reported all `i`, but it reported only `i - 1` so far.
//!
//! **Why it ends.** By the same argument no route is left once nothing is open, even if
//! paths are parked. Between two routes, each node is expanded a bounded number of times.

use alloc::collections::BinaryHeap;
use alloc::vec::Vec;
use core::cmp::Reverse;

use hashbrown::{HashMap, HashSet};
use search_core::{Budget, Cost};

use super::JumpGraph;
use crate::grid::{GridCell, GridStep, Octile, UniformGrid, is_open};
use crate::open_list::OpenList;
use crate::outcome::{Outcome, SearchResult, Solution, Stats};
use crate::problem::Successors;
use crate::space::NodeId;

/// A path from a start to a node of the jump graph.
#[derive(Debug, Clone, Copy)]
struct Label {
    /// The node the path ends at: the cell and the direction it was reached in.
    state: (GridCell, GridStep),
    /// The cost of the path.
    cost: Octile,
    /// The path without its last segment; `None` at a start.
    parent: Option<NodeId>,
}

/// What the search knows about a node of the jump graph.
#[derive(Debug, Default)]
struct Visits {
    /// How many paths to the node were expanded.
    expanded: u64,
    /// The paths to the node that wait for the next route, cheapest first.
    parked: BinaryHeap<Reverse<(Octile, NodeId)>>,
}

/// Multi-Solution Jump Point Search: the ways from a start to a goal around the obstacles of
/// an 8-connected grid, cheapest first.
///
/// Each call of [`JpsRoutes::next_route`] returns one route. Two routes never differ only in
/// the order of their moves: they pass at least one obstacle on different sides, or circle
/// it a different number of times (they are not *homotopic*). Each route is a cheapest path
/// of its kind, no kind is left out, and the first route is a cheapest path. Routes of equal
/// cost come in no particular order. Use it to offer alternative routes, to spread agents
/// over several of them, or to have a plan B when a passage closes.
///
/// Moves, costs and the sparse form of a [`Solution`] are those of [`jps`](crate::jps()). A
/// route can visit a cell twice, or pass through the goal and come back: a full round around
/// an obstacle makes a new kind of route. So if the goal can be reached and there is an
/// obstacle to circle, the routes never run out. With none, there is at most one per start.
/// To use only routes that visit no cell twice, skip the others, but limit how many routes
/// you ask for: there may be no further one.
///
/// The search keeps every path it has built, so memory grows with the work in
/// [`JpsRoutes::stats`]. Route `i` needs at most `i` expansions of each pair of a cell and an
/// arrival direction. Between scattered single obstacles, many routes have the same cost,
/// and most of them differ little.
///
/// # Examples
///
/// ```
/// use heuristic_search::{JpsRoutes, Limits, Octile, UniformGrid};
///
/// /// A 7 x 5 room with a pillar of 1 x 2 cells.
/// struct Room;
///
/// impl UniformGrid for Room {
///     fn width(&self) -> usize {
///         7
///     }
///
///     fn height(&self) -> usize {
///         5
///     }
///
///     fn is_passable(&self, x: usize, y: usize) -> bool {
///         x != 3 || !(1..3).contains(&y)
///     }
/// }
///
/// let mut routes = JpsRoutes::new(Room, (0, 1), (6, 1));
/// let mut next = || routes.next_route(Limits::NONE).into_solution().expect("another way");
///
/// // Above the pillar, then below it.
/// assert_eq!(next().cost, Octile::new(4, 2));
/// assert_eq!(next().cost, Octile::new(2, 4));
/// ```
pub struct JpsRoutes<G> {
    /// The grid.
    grid: G,
    /// The goal cell.
    goal: GridCell,
    /// Every path built so far, indexed by [`NodeId`].
    labels: Vec<Label>,
    /// The paths to expand, by `f`.
    open: OpenList<Octile>,
    /// The nodes of the jump graph that were expanded.
    visits: HashMap<(GridCell, GridStep), Visits>,
    /// The nodes with parked paths, each once.
    waiting: Vec<(GridCell, GridStep)>,
    /// How often a node may be expanded: the number of the route to find next.
    cap: u64,
    /// The route returned last. It is expanded when the next one is wanted.
    returned: Option<NodeId>,
    /// Counters over every call so far.
    total: Stats,
}

impl<G: UniformGrid> JpsRoutes<G> {
    /// Prepares a search from `start` to `goal`. Expands nothing until
    /// [`JpsRoutes::next_route`].
    ///
    /// The search owns `grid`; a reference is a grid too. The grid must not change.
    #[must_use]
    pub fn new(grid: G, start: GridCell, goal: GridCell) -> Self {
        Self::new_multi(grid, [start], goal)
    }

    /// Prepares a search from several start cells at once: the routes from all of them, in one
    /// order by cost. Routes from different starts are different routes.
    ///
    /// Blocked and off-grid starts are skipped, and repeated starts count once.
    #[must_use]
    pub fn new_multi(grid: G, starts: impl IntoIterator<Item = GridCell>, goal: GridCell) -> Self {
        let mut search = Self {
            grid,
            goal,
            labels: Vec::new(),
            open: OpenList::new(),
            visits: HashMap::new(),
            waiting: Vec::new(),
            cap: 1,
            returned: None,
            total: Stats::default(),
        };

        let mut seen = HashSet::new();
        for start in starts {
            if is_open(&search.grid, start) && seen.insert(start) {
                let label = Label {
                    state: (start, (0, 0)),
                    cost: Octile::ZERO,
                    parent: None,
                };
                open_label(&mut search.labels, &mut search.open, goal, label);
            }
        }

        search
    }

    /// Finds the next route: a cheapest path among the kinds of route not returned yet.
    ///
    /// [`Outcome::Unsolvable`] means that there is no further route, or none at all if this is
    /// the first call; every later call returns it again. [`Outcome::LimitReached`] means that
    /// `budget` stopped the search; the next call continues there. The budget and the returned
    /// stats cover this call only.
    pub fn next_route(
        &mut self,
        mut budget: impl Budget<Stats>,
    ) -> SearchResult<GridCell, GridStep, Octile> {
        let mut stats = Stats::default();
        let outcome = self.advance(&mut budget, &mut stats);
        self.total = self.total.plus(stats);

        SearchResult { outcome, stats }
    }

    /// Counters over every [`JpsRoutes::next_route`] so far.
    #[must_use]
    pub fn stats(&self) -> Stats {
        self.total
    }

    /// Searches until the next path to the goal is popped, nothing is open or `budget` is
    /// used up.
    fn advance(
        &mut self,
        budget: &mut impl Budget<Stats>,
        stats: &mut Stats,
    ) -> Outcome<GridCell, GridStep, Octile> {
        if let Some(route) = self.returned {
            if budget.exhausted(stats) {
                return Outcome::LimitReached;
            }

            self.returned = None;
            self.cap += 1;
            self.unpark();
            self.expand(route, stats);
        }

        while let Some((label, _)) = self.open.peek_where(|_, _| true) {
            // The goal needs no cap: each expansion of it belongs to a route.
            let at_goal = self.labels[label].state.0 == self.goal;
            let parks = !at_goal && self.is_spent(label);
            if !at_goal && !parks && budget.exhausted(stats) {
                return Outcome::LimitReached;
            }

            self.open.pop_where(|_, _| true);
            if at_goal {
                self.returned = Some(label);
                return Outcome::Found(self.route(label));
            }

            if parks {
                self.park(label);
            } else {
                self.expand(label, stats);
            }
        }

        Outcome::Unsolvable
    }

    /// Returns `true` if the node that `label` ends at was expanded as often as it may be.
    fn is_spent(&self, label: NodeId) -> bool {
        self.visits
            .get(&self.labels[label].state)
            .is_some_and(|visits| visits.expanded >= self.cap)
    }

    /// Keeps `label` for a later route.
    fn park(&mut self, label: NodeId) {
        let Label { state, cost, .. } = self.labels[label];
        let parked = &mut self.visits.entry(state).or_default().parked;
        if parked.is_empty() {
            self.waiting.push(state);
        }

        parked.push(Reverse((cost, label)));
    }

    /// Opens the cheapest parked path of each node.
    fn unpark(&mut self) {
        let Self {
            goal,
            open,
            visits,
            waiting,
            ..
        } = self;

        waiting.retain(|state| {
            let parked = &mut visits
                .get_mut(state)
                .expect("a waiting node has visits")
                .parked;
            if let Some(Reverse((cost, label))) = parked.pop() {
                open.push(label, estimate(cost, state.0, *goal), cost);
            }

            !parked.is_empty()
        });
    }

    /// Opens the paths that extend `label` by one jump.
    fn expand(&mut self, label: NodeId, stats: &mut Stats) {
        let Label { state, cost, .. } = self.labels[label];
        self.visits.entry(state).or_default().expanded += 1;
        stats.expanded += 1;

        let Self {
            grid,
            goal,
            labels,
            open,
            ..
        } = self;
        let graph = JumpGraph { grid, goal: *goal };
        graph.successors(&state, |_, next, step_cost| {
            stats.generated += 1;
            let next = Label {
                state: next,
                cost: cost.saturating_add(step_cost),
                parent: Some(label),
            };
            open_label(labels, open, *goal, next);
        });
    }

    /// The path `label` as a sparse solution.
    fn route(&self, label: NodeId) -> Solution<GridCell, GridStep, Octile> {
        let mut states = Vec::new();
        let mut actions = Vec::new();
        let mut at = Some(label);
        while let Some(id) = at {
            let Label { state, parent, .. } = self.labels[id];
            states.push(state.0);
            if parent.is_some() {
                actions.push(state.1);
            }

            at = parent;
        }

        states.reverse();
        actions.reverse();

        Solution {
            states,
            actions,
            cost: self.labels[label].cost,
        }
    }
}

/// Stores the path `label` and opens it.
fn open_label(labels: &mut Vec<Label>, open: &mut OpenList<Octile>, goal: GridCell, label: Label) {
    let key = estimate(label.cost, label.state.0, goal);
    open.push(labels.len(), key, label.cost);
    labels.push(label);
}

/// `f` of a path of cost `cost` to `cell`: what a route to `goal` over it costs at least.
fn estimate(cost: Octile, cell: GridCell, goal: GridCell) -> Octile {
    cost.saturating_add(Octile::between(cell, goal))
}
