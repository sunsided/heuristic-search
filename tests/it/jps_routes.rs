//! [`JpsRoutes`] against a search that tells homotopy classes apart by a topological
//! signature: a word with one letter for each obstacle that a path passes above, with its
//! direction, in which a letter and its inverse cancel. Written without the crate's grid
//! helpers and without jump points.

use std::cmp::Reverse;
use std::collections::{BTreeSet, BinaryHeap, HashMap};

use heuristic_search::{
    GridCell, GridStep, JpsRoutes, Limits, Octile, Outcome, Solution, UniformGrid, jps,
};
use proptest::prelude::*;

use crate::jps::{Map, map_and_cells, oracle};

/// How many routes the comparisons look at.
const ROUTES: usize = 12;

/// The signature of a path: the punctures it passes below, `true` for a move to the right.
type Word = Vec<((i64, i64), bool)>;

/// A cell with signed coordinates.
type Point = (i64, i64);

/// `cell` with signed coordinates.
fn signed((x, y): GridCell) -> Point {
    (i64::try_from(x).unwrap(), i64::try_from(y).unwrap())
}

/// Appends the crossings of the unit move from `from` to `to` to `word` and cancels pairs.
///
/// Four cells in a square that are not all open are a *puncture*: no path sweeps over the
/// square. Each puncture has a ray downwards. The rays of the same column are a little apart,
/// in the order of their rows, so that they never touch.
fn cross(map: &Map, word: &mut Word, from: Point, to: Point) {
    if from.0 == to.0 {
        return;
    }

    let column = from.0.min(to.0);
    let punctured = |row: i64| {
        [(0, 0), (1, 0), (0, 1), (1, 1)]
            .iter()
            .any(|(dx, dy)| !map.free(column + dx, row + dy))
    };
    // The move is at height `(from.1 + to.1) / 2`, the puncture of `row` at `row + 1/2`.
    let mut above: Vec<i64> = (0..from.1.max(to.1))
        .filter(|&row| 2 * row + 1 < from.1 + to.1 && punctured(row))
        .collect();
    let right = to.0 > from.0;
    if !right {
        above.reverse();
    }

    for row in above {
        let letter = (column, row);
        if word.last() == Some(&(letter, !right)) {
            word.pop();
        } else {
            word.push((letter, right));
        }
    }
}

/// The costs of a cheapest path of each homotopy class, with its word, cheapest first: at most
/// `count` of them. Dijkstra over pairs of a cell and a word, with `count` expansions per cell.
fn classes(map: &Map, start: GridCell, goal: GridCell, count: usize) -> Vec<(Octile, Word)> {
    let (start, goal) = (signed(start), signed(goal));
    let mut found = Vec::new();
    if !map.free(start.0, start.1) {
        return found;
    }

    let mut open = BinaryHeap::from([Reverse((Octile::new(0, 0), start, Word::new()))]);
    let mut closed = BTreeSet::new();
    let mut expanded: HashMap<Point, usize> = HashMap::new();
    while let Some(Reverse((cost, at, word))) = open.pop() {
        let times = expanded.entry(at).or_default();
        if *times == count || !closed.insert((at, word.clone())) {
            continue;
        }

        *times += 1;
        if at == goal {
            found.push((cost, word.clone()));
            if found.len() == count {
                break;
            }
        }

        for (dx, dy) in (-1..=1).flat_map(|dx| (-1..=1).map(move |dy| (dx, dy))) {
            if (dx, dy) == (0, 0) || !map.allowed(at, (dx, dy)) {
                continue;
            }

            let next = (at.0 + dx, at.1 + dy);
            let mut word = word.clone();
            cross(map, &mut word, at, next);
            open.push(Reverse((cost + move_cost((dx, dy)), next, word)));
        }
    }

    found
}

/// The cost of one unit move.
fn move_cost((dx, dy): Point) -> Octile {
    if dx == 0 || dy == 0 {
        Octile::STRAIGHT
    } else {
        Octile::DIAGONAL
    }
}

/// Walks a sparse route move by move, checks every move, and returns its cost and its word.
fn trace(map: &Map, route: &Solution<GridCell, GridStep, Octile>) -> (Octile, Word) {
    let mut cost = Octile::new(0, 0);
    let mut word = Word::new();
    for (ends, &(dx, dy)) in route.states.windows(2).zip(&route.actions) {
        let (mut at, to) = (signed(ends[0]), signed(ends[1]));
        let step = (i64::from(dx), i64::from(dy));
        while at != to {
            assert!(
                map.allowed(at, step),
                "illegal move from {at:?} by {step:?}"
            );
            let next = (at.0 + step.0, at.1 + step.1);
            cross(map, &mut word, at, next);
            cost = cost + move_cost(step);
            at = next;
        }
    }

    (cost, word)
}

/// The next `count` routes of `routes`; fewer if there are no more.
fn take<G: UniformGrid>(
    routes: &mut JpsRoutes<G>,
    count: usize,
) -> Vec<Solution<GridCell, GridStep, Octile>> {
    (0..count)
        .map_while(|_| routes.next_route(Limits::NONE).into_solution())
        .collect()
}

/// Checks the first routes on `map` against [`classes`].
fn check(map: &Map, start: GridCell, goal: GridCell) {
    let expected = classes(map, start, goal, ROUTES);
    let mut search = JpsRoutes::new(map, start, goal);
    let routes = take(&mut search, ROUTES);

    let costs: Vec<Octile> = routes.iter().map(|route| route.cost).collect();
    let expected_costs: Vec<Octile> = expected.iter().map(|(cost, _)| *cost).collect();
    assert_eq!(costs, expected_costs);

    let mut words = BTreeSet::new();
    for route in &routes {
        assert_eq!((route.states[0], *route.goal()), (start, goal));
        let (cost, word) = trace(map, route);
        assert_eq!(cost, route.cost);
        assert!(words.insert(word), "a class was reported twice: {route:?}");
    }

    // Classes that tie with the last one can be others in each list.
    let last = costs.last().copied().filter(|_| routes.len() == ROUTES);
    for (cost, word) in expected {
        assert!(
            Some(cost) == last || words.contains(&word),
            "a class of cost {cost} is missing"
        );
    }

    if routes.len() < ROUTES {
        assert_eq!(search.next_route(Limits::NONE).outcome, Outcome::Unsolvable);
    }
}

/// Figure 1 of the paper in small: between two obstacles, around each side, and rounds.
#[test]
fn two_obstacles_give_ways_between_and_around() {
    let map = Map::parse(&[
        ".........",
        "...##....",
        ".........",
        "...##....",
        ".........",
        ".........",
    ]);

    let costs: Vec<Octile> = take(&mut JpsRoutes::new(&map, (0, 2), (8, 2)), 3)
        .iter()
        .map(|route| route.cost)
        .collect();
    assert_eq!(
        costs,
        [Octile::new(8, 0), Octile::new(4, 4), Octile::new(4, 4)]
    );
    check(&map, (0, 2), (8, 2));
}

/// Without an obstacle to go around there is one route, and then none.
#[test]
fn open_grid_has_one_route() {
    let map = Map::parse(&["......", "......", "......"]);
    let mut routes = JpsRoutes::new(&map, (0, 0), (5, 1));

    assert_eq!(take(&mut routes, 5).len(), 1);
    assert_eq!(routes.next_route(Limits::NONE).outcome, Outcome::Unsolvable);
}

/// A start with a pillar to circle and a goal behind a wall: the search must not circle
/// forever.
#[test]
fn unreachable_goal_ends_the_search() {
    let map = Map::parse(&["......#.", "..##..#.", "......#.", "......#."]);

    for goal in [(7, 1), (2, 1), (20, 20)] {
        let mut routes = JpsRoutes::new(&map, (0, 0), goal);
        assert_eq!(routes.next_route(Limits::NONE).outcome, Outcome::Unsolvable);
        assert!(routes.stats().expanded <= 8 * 32 + 1);
    }
}

/// A start that is the goal is a route of no moves; the next ones circle the pillar, once in
/// each direction. No round has a diagonal move, since the pillar is at every corner.
#[test]
fn rounds_from_the_goal_to_itself() {
    let map = Map::parse(&["...", ".#.", "..."]);
    let routes = take(&mut JpsRoutes::new(&map, (0, 0), (0, 0)), 5);

    let costs: Vec<Octile> = routes.iter().map(|route| route.cost).collect();
    assert_eq!(costs, [0, 8, 8, 16, 16].map(|moves| Octile::new(moves, 0)));
    assert!(routes[0].is_empty());
    assert_ne!(routes[1].actions[0], routes[2].actions[0]);
    check(&map, (0, 0), (0, 0));
}

/// Blocked, off-grid and missing starts have no routes; repeated starts count once.
#[test]
fn starts() {
    let map = Map::parse(&["....", ".##.", "...."]);
    let none = JpsRoutes::new_multi(&map, [(1, 1), (9, 9)], (3, 0))
        .next_route(Limits::NONE)
        .outcome;
    assert_eq!(none, Outcome::Unsolvable);

    let once = take(&mut JpsRoutes::new(&map, (0, 0), (3, 0)), 6);
    let twice = take(&mut JpsRoutes::new_multi(&map, [(0, 0), (0, 0)], (3, 0)), 6);
    assert_eq!(once, twice);
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(1024))]

    /// The routes are exactly the cheapest homotopy classes, each once, by a legal path of
    /// the cost of its class.
    #[test]
    fn routes_are_the_cheapest_classes((map, start, goal) in map_and_cells()) {
        check(&map, start, goal);
    }

    /// The first route costs what JPS and Dijkstra find.
    #[test]
    fn first_route_is_a_cheapest_path((map, start, goal) in map_and_cells()) {
        let first = JpsRoutes::new(&map, start, goal).next_route(Limits::NONE);
        let cost = first.solution().map(|route| route.cost);

        prop_assert_eq!(cost, oracle(&map, start, goal));
        prop_assert_eq!(cost, jps(&map, start, goal, Limits::NONE).solution().map(|s| s.cost));
    }

    /// Small budgets change neither the routes nor the total work.
    #[test]
    fn budgets_only_pause((map, start, goal) in map_and_cells(), slice in 1_u64..5) {
        let mut whole = JpsRoutes::new(&map, start, goal);
        let expected = take(&mut whole, 4);

        let mut paused = JpsRoutes::new(&map, start, goal);
        let mut routes = Vec::new();
        let mut summed = 0;
        while routes.len() < 4 {
            let result = paused.next_route(Limits::expansions(slice));
            prop_assert!(result.stats.expanded <= slice);
            summed += result.stats.expanded;
            match result.outcome {
                Outcome::Found(route) => routes.push(route),
                Outcome::LimitReached => {}
                Outcome::Unsolvable | Outcome::Cutoff => break,
            }
        }

        prop_assert_eq!(routes, expected);
        prop_assert_eq!(summed, paused.stats().expanded);
        prop_assert_eq!(paused.stats(), whole.stats());
    }

    /// Several starts give the routes of each start, merged by cost.
    #[test]
    fn several_starts_merge((map, start, goal) in map_and_cells(), other in (0_usize..15, 0_usize..15)) {
        prop_assume!(start != other);
        let mut expected: Vec<Octile> = [start, other]
            .into_iter()
            .flat_map(|start| take(&mut JpsRoutes::new(&map, start, goal), 6))
            .map(|route| route.cost)
            .collect();
        expected.sort();
        expected.truncate(6);

        let merged = take(&mut JpsRoutes::new_multi(&map, [start, other], goal), 6);
        let costs: Vec<Octile> = merged.iter().map(|route| route.cost).collect();
        prop_assert_eq!(costs, expected);
    }
}
