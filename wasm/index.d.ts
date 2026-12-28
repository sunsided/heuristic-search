/**
 * Heuristic search on grids and graphs.
 *
 * Every search takes a {@link Problem} and returns a {@link Result}, so trying another
 * algorithm changes the call, not the problem. A search runs to its end before it returns.
 * Pass a limit, and in a browser call long searches from a Web Worker, so that the page stays
 * responsive. Invalid arguments throw an `Error`.
 *
 * Costs are JavaScript numbers. Sums of whole numbers are exact, others are rounded as usual,
 * and "optimal" holds up to that rounding.
 */

/** A step on a grid. `[0, 1]` goes to the next row, which is the one below. */
export type GridStep = [dx: -1 | 0 | 1, dy: -1 | 0 | 1];

/**
 * An 8-connected grid. Its states are numbers: the cell in column `x` of row `y` is
 * `y * width + x`. A straight step costs 1 and a diagonal one `Math.SQRT2`. Diagonal steps do
 * not cut corners: both cells next to them must be free.
 */
export interface GridGraph {
  type: "grid";
  /** The rows from top to bottom, all of the same length: `.` is free, `@` is blocked. */
  rows: string[];
}

/** A graph given by its edges. Its states are the vertices `0` to `vertexCount - 1`. */
export interface EdgeGraph {
  type: "edges";
  vertexCount: number;
  /** Costs must be from 0 to 1e300. The action of an edge is its index in this list. */
  edges: [from: number, to: number, cost: number][];
  /** `false` if every edge goes both ways. */
  directed: boolean;
}

/** One way to go on from a state. */
export interface Edge<S, A = unknown> {
  /** The state the edge leads to; from `predecessors`, the one it comes from. */
  state: S;
  /** From 0 to 1e300. */
  cost: number;
  /** The label of the edge in solutions. `null` there if it is missing. */
  action?: A;
}

/**
 * A graph of any size whose edges come from functions.
 *
 * A state is any JSON value: a number, a string, an array, an object. Two states are the same
 * if `JSON.stringify` gives the same text, so always build objects with their keys in the same
 * order. Do not change a state after you have returned it.
 */
export interface ImplicitGraph<S = any, A = any, N = S> {
  type: "implicit";
  /** The edges out of a state. */
  successors: (state: S) => Edge<S, A>[];
  /**
   * The edges into a state, with the same actions and costs as in `successors`. The searches
   * from both ends need it, and so do {@link Landmarks} and {@link FlowField}.
   */
  predecessors?: (node: N) => Edge<N, A>[];
}

export type Graph = GridGraph | EdgeGraph | ImplicitGraph;

/** The states of a graph. */
export type StateOf<G extends Graph> = G extends ImplicitGraph<infer S, any, any> ? S : number;

/** The actions of a graph: what a solution calls its edges. */
export type ActionOf<G extends Graph> = G extends GridGraph
  ? GridStep
  : G extends EdgeGraph
    ? number
    : G extends ImplicitGraph<any, infer A, any>
      ? A
      : never;

/** What the backward side of a search calls a state. Differs only with `meets`. */
export type NodeOf<G extends Graph> = G extends ImplicitGraph<any, any, infer N> ? N : number;

/**
 * An estimate of the cost from a state to the nearest goal: a number from 0, or `Infinity` if
 * there is no way. It is admissible if it is never too high, and consistent if it never drops
 * by more than the cost of an edge.
 */
export type Heuristic<S> = ((state: S) => number) | LandmarkHeuristic<S> | LearnedHeuristic<S>;

/** Where a search starts: one state, or several with cost 0 each. */
export type Starts<S> = { start: S; starts?: undefined } | { starts: S[]; start?: undefined };

/** Explicit goals: one state, or several of which any will do. */
export type Goals<S> = { goal: S; goals?: undefined } | { goals: S[]; goal?: undefined };

interface ProblemBase<G extends Graph> {
  graph: G;
  /**
   * Default: on a grid with `goal` or `goals` the distance on a grid without obstacles, else 0.
   */
  heuristic?: Heuristic<StateOf<G>>;
  /**
   * An estimate of the cost from the nearest start to a state, for the searches from both
   * ends. The others ignore it. Default: as for `heuristic`.
   */
  backwardHeuristic?: Heuristic<StateOf<G>>;
}

/** A problem with explicit goals. */
export type GoalProblem<G extends Graph = Graph> = ProblemBase<G> &
  Starts<StateOf<G>> &
  Goals<StateOf<G>> & { isGoal?: undefined };

/** What to search for. */
export type Problem<G extends Graph = Graph> =
  | GoalProblem<G>
  | (ProblemBase<G> &
      Starts<StateOf<G>> & {
        /** Returns `true` for the goals. */
        isGoal: (state: StateOf<G>) => boolean;
        goal?: undefined;
        goals?: undefined;
      });

/**
 * A problem for a search from both ends. The graph needs `predecessors`.
 *
 * The two sides meet in equal states. With `meets` they meet wherever the function says so,
 * and the backward side may use nodes of its own kind, such as subgoals that stand for many
 * states. The search then applies the actions of the backward side in order, and throws an
 * `Error` if one of them is not possible. The heuristics must accept states and nodes.
 */
export type BidirectionalProblem<G extends Graph = Graph> =
  | (GoalProblem<G> & { meets?: undefined })
  | ({
      graph: G;
      heuristic?: Heuristic<StateOf<G> | NodeOf<G>>;
      backwardHeuristic?: Heuristic<StateOf<G> | NodeOf<G>>;
      meets: (state: StateOf<G>, node: NodeOf<G>) => boolean;
    } & Starts<StateOf<G>> &
      Goals<NodeOf<G>>);

/** When a search gives up. Without a limit it can run forever on an infinite graph. */
export interface Limits {
  /** The most expansions, as counted in {@link Stats.expanded}. */
  maxExpansions?: number;
  /** The longest time in milliseconds. The search returns shortly after it. */
  timeoutMs?: number;
}

/** The counters of a search. */
export interface Stats {
  /** States whose edges were listed. */
  expanded: number;
  /** Edges that were listed. */
  generated: number;
  /** States that were expanded again after a cheaper path to them turned up. */
  reopened: number;
  /** Calls of `evaluate` in {@link lazySp}. */
  evaluations: number;
}

/** A path without labels. */
export interface Path<S> {
  /** From the start to the goal. */
  states: S[];
  cost: number;
}

/** A path. */
export interface Solution<S, A> extends Path<S> {
  /** `actions[i]` leads from `states[i]` to `states[i + 1]`. */
  actions: A[];
}

/**
 * How a search ended:
 *
 * - `"found"`: there is a solution.
 * - `"unsolvable"`: no goal can be reached.
 * - `"limitReached"`: a limit stopped the search before it could tell.
 * - `"cutoff"`: the search left out states because of its depth, width or memory, and found no
 *   goal. A larger value may find one.
 */
export type Outcome<P> =
  | { status: "found"; solution: P; stats: Stats }
  | { status: "unsolvable" | "limitReached" | "cutoff"; solution?: undefined; stats: Stats };

/** The {@link Outcome} of a search on a graph of type `G`. */
export type Result<G extends Graph = Graph> = Outcome<Solution<StateOf<G>, ActionOf<G>>>;

/** The {@link Outcome} of a search whose paths have no labels. */
export type PathResult<S> = Outcome<Path<S>>;

/** What a search that improves its solution returns. */
export interface AnytimeResult<G extends Graph = Graph> {
  /** The best solution so far, if there is one. */
  solution?: Solution<StateOf<G>, ActionOf<G>>;
  /** `true` if the search ended by itself: the solution keeps the promise of the search. */
  complete: boolean;
  stats: Stats;
}

/** A factor from 1 to 1000000, rounded down to thousandths. */
export type Weight = number;

/** Breadth-first search: the fewest edges. */
export function bfs<G extends Graph>(problem: Problem<G>, options?: Limits): Result<G>;

/** Dijkstra's algorithm: the cheapest path, without a heuristic. */
export function dijkstra<G extends Graph>(problem: Problem<G>, options?: Limits): Result<G>;

/** A\*: the cheapest path if the heuristic is admissible. */
export function aStar<G extends Graph>(problem: Problem<G>, options?: Limits): Result<G>;

/**
 * Weighted A\*: at most `weight` times the cheapest cost. Weights below 1 are allowed and lean
 * towards Dijkstra's algorithm.
 */
export function weightedAStar<G extends Graph>(
  problem: Problem<G>,
  options: Limits & { weight: number },
): Result<G>;

/** Greedy best-first search: some path, often fast. */
export function gbfs<G extends Graph>(problem: Problem<G>, options?: Limits): Result<G>;

/** Fringe search: the cheapest path, without a priority queue. */
export function fringeSearch<G extends Graph>(problem: Problem<G>, options?: Limits): Result<G>;

/** Depth-first search: some path. */
export function dfs<G extends Graph>(problem: Problem<G>, options?: Limits): Result<G>;

/** Depth-first search for a path with at most `depth` edges. */
export function depthLimitedDfs<G extends Graph>(
  problem: Problem<G>,
  options: Limits & { depth: number },
): Result<G>;

/**
 * Iterative deepening depth-first search: the fewest edges. Without a limit it never ends if
 * the graph has a cycle and no goal can be reached.
 */
export function iddfs<G extends Graph>(problem: Problem<G>, options?: Limits): Result<G>;

/** IDA\*: the cheapest path with little memory. Slow if the costs take many values. */
export function idaStar<G extends Graph>(problem: Problem<G>, options?: Limits): Result<G>;

/** IDA\* that remembers up to `capacity` states, at most 16777216. */
export function idaStarTt<G extends Graph>(
  problem: Problem<G>,
  options: Limits & { capacity: number },
): Result<G>;

/** Recursive best-first search: the cheapest path with little memory. */
export function rbfs<G extends Graph>(problem: Problem<G>, options?: Limits): Result<G>;

/** SMA\*: the cheapest path that A\* can find while it keeps at most `memory` states. */
export function smaStar<G extends Graph>(
  problem: Problem<G>,
  options: Limits & { memory: number },
): Result<G>;

/** Beam search: keeps the `width` best states of each depth. Can miss every goal. */
export function beamSearch<G extends Graph>(
  problem: Problem<G>,
  options: Limits & { width: number },
): Result<G>;

/**
 * Beam-stack search: a beam search that goes back for what it left out. The solution is the
 * cheapest one once the search is complete.
 */
export function beamStackSearch<G extends Graph>(
  problem: Problem<G>,
  options: Limits & {
    width: number;
    /** Called with each better solution. */
    onSolution?: (solution: Solution<StateOf<G>, ActionOf<G>>) => void;
  },
): AnytimeResult<G>;

export interface AnytimeOptions<G extends Graph = Graph> extends Limits {
  /** Called with each better solution and a lower bound on the cheapest cost. */
  onSolution?: (solution: Solution<StateOf<G>, ActionOf<G>>, lowerBound: number) => void;
}

/** ARA\*: Weighted A\* with one weight after the other, keeping what it has learned. */
export function araStar<G extends Graph>(
  problem: Problem<G>,
  options: AnytimeOptions<G> & {
    /** From high to low. End with 1 for the cheapest path. */
    weights: Weight[];
  },
): AnytimeResult<G>;

/** ANA\*: better and better solutions without parameters, in the end the cheapest. */
export function anaStar<G extends Graph>(
  problem: Problem<G>,
  options?: AnytimeOptions<G>,
): AnytimeResult<G>;

/**
 * Focal search: at most `weight` times the cheapest cost. Among the states that keep this
 * promise, it expands the one with the smallest `focal`.
 */
export function focalSearch<G extends Graph>(
  problem: Problem<G>,
  options: Limits & {
    weight: Weight;
    /** Any number. `parent` is `undefined` for a start. */
    focal: (
      state: StateOf<G>,
      parent: { key: number; state: StateOf<G>; action: ActionOf<G>; cost: number } | undefined,
    ) => number;
  },
): Result<G>;

/** Explicit Estimation Search: at most `weight` times the cheapest cost. */
export function ees<G extends Graph>(
  problem: Problem<G>,
  options: Limits & {
    weight: Weight;
    /** The best guess of the cost to the goal. It may be too high. */
    costToGo: Heuristic<StateOf<G>>;
    /** The best guess of the number of edges to the goal. */
    distanceToGo: Heuristic<StateOf<G>>;
  },
): Result<G>;

/** Dynamic Potential Search: at most `weight` times the cheapest cost. */
export function dps<G extends Graph>(
  problem: Problem<G>,
  options: Limits & { weight: Weight },
): Result<G>;

/**
 * Multi-heuristic A\*: at most `heuristicWeight * anchorWeight` times the cheapest cost, if
 * the heuristic of the problem is consistent.
 */
export function mhaStar<G extends Graph>(
  problem: Problem<G>,
  options: Limits & {
    /** More heuristics. They need not be admissible. */
    heuristics: Heuristic<StateOf<G>>[];
    heuristicWeight: Weight;
    anchorWeight: Weight;
  },
): Result<G>;

/**
 * LazySP: the cheapest path if the true cost of an edge is expensive to find out. The costs in
 * the graph are lower bounds, and only edges on promising paths are evaluated.
 */
export function lazySp<G extends Graph>(
  problem: Problem<G>,
  options: Limits & {
    /** The true cost of an edge; `Infinity` if it cannot be used. */
    evaluate: (from: StateOf<G>, action: ActionOf<G>, to: StateOf<G>) => number;
    /** Which edges of a path to evaluate first. Default: `"forward"`. */
    selector?: "forward" | "reverse" | "alternate" | "bisection" | "all";
  },
): Result<G>;

/** Breadth-first search from both ends: the fewest edges. */
export function bidirectionalBfs<G extends Graph>(
  problem: BidirectionalProblem<G>,
  options?: Limits,
): Result<G>;

/** Dijkstra's algorithm from both ends: the cheapest path. */
export function bidirectionalDijkstra<G extends Graph>(
  problem: BidirectionalProblem<G>,
  options?: Limits,
): Result<G>;

/** Near-Optimal Bidirectional Search: the cheapest path if both heuristics are admissible. */
export function nbs<G extends Graph>(
  problem: BidirectionalProblem<G>,
  options?: Limits,
): Result<G>;

/** DIBBS: the cheapest path if both heuristics are consistent. */
export function dibbs<G extends Graph>(
  problem: BidirectionalProblem<G>,
  options?: Limits,
): Result<G>;

/** BAE\*: the cheapest path if both heuristics are consistent. */
export function baeStar<G extends Graph>(
  problem: BidirectionalProblem<G>,
  options?: Limits,
): Result<G>;

/** MM: the cheapest path if both heuristics are admissible. The sides meet in the middle. */
export function mm<G extends Graph>(
  problem: BidirectionalProblem<G>,
  options?: Limits,
): Result<G>;

/** A problem on a grid. These searches have their own heuristic and take one goal. */
export type GridProblem = GoalProblem<GridGraph>;

/**
 * Jump point search: the cheapest path on a grid. Much faster than {@link aStar} on maps with
 * open areas or rooms, but not among many scattered obstacles.
 */
export function jps(problem: GridProblem, options?: Limits): Result<GridGraph>;

/**
 * The ways around the obstacles of a grid, cheapest first. Two routes pass at least one obstacle
 * on different sides, or circle it a different number of times, and each is a cheapest path of
 * its kind. A route may visit a cell twice. With an obstacle to circle, the routes never run out.
 * It has its own copy of the grid.
 */
export class JpsRoutes {
  constructor(problem: GridProblem);

  /**
   * The next route; `"unsolvable"` if there is no further one. After a limit, the next call
   * continues the search. The limits and the stats of the result are those of this call.
   */
  nextRoute(options?: Limits): Result<GridGraph>;

  /** The counters of every call so far. */
  readonly stats: Stats;

  /** Frees the memory. Without it, the garbage collector does so at some time. */
  free(): void;
}

/**
 * Theta\*: a short path between cells at any angle. Its states are the cells where the path
 * turns, and its cost is its length.
 */
export function thetaStar(problem: GridProblem, options?: Limits): PathResult<number>;

/** Lazy Theta\*: like {@link thetaStar} with fewer checks of the line of sight. */
export function lazyThetaStar(problem: GridProblem, options?: Limits): PathResult<number>;

/**
 * A search that stops at its limit and continues with the next call, to spread it over several
 * frames. It has its own copy of a graph that is data. After a function of the problem has
 * thrown, every call throws the same error.
 */
export class AStarSearch<G extends Graph = Graph> {
  constructor(
    problem: Problem<G>,
    options?:
      | { algorithm?: "aStar" | "gbfs" | "dijkstra"; weight?: undefined }
      | { algorithm: "weightedAStar"; weight: number },
  );

  /** Continues the search. The limits and the stats of the result are those of this call. */
  compute(options?: Limits): Result<G>;

  /** The counters of every call so far. */
  readonly stats: Stats;

  /** Frees the memory. Without it, the garbage collector does so at some time. */
  free(): void;
}

/**
 * The cost and the next step to the nearest goal, for every state that reaches one: one search
 * for any number of agents. An implicit graph needs `predecessors`.
 */
export class FlowField<G extends Graph = Graph> {
  constructor(problem: { graph: G } & Goals<StateOf<G>>, options?: Limits);

  /** Replaces the field by one for other goals, and for another graph if there is one. */
  rebuild(problem: { graph?: G } & Goals<StateOf<G>>, options?: Limits): void;

  /** The cost from `state` to the nearest goal; `undefined` if it reaches none. */
  cost(state: StateOf<G>): number | undefined;

  /** The first edge of a cheapest path; `undefined` at a goal or if `state` reaches none. */
  next(
    state: StateOf<G>,
  ): { action: ActionOf<G>; state: StateOf<G>; cost: number } | undefined;

  /** A cheapest path to a goal; `undefined` if `state` reaches none. */
  path(state: StateOf<G>): Solution<StateOf<G>, ActionOf<G>> | undefined;

  /** `false` if a limit stopped the search, so that some states are missing. */
  readonly complete: boolean;
  readonly stats: Stats;

  /** Frees the memory. Without it, the garbage collector does so at some time. */
  free(): void;
}

/**
 * Exact distances to and from a few states, which give a good heuristic for any two states of
 * the same graph. An implicit graph needs `predecessors` and must be finite.
 */
export class Landmarks<S = any> {
  constructor(settings: {
    graph: Graph & (GridGraph | EdgeGraph | ImplicitGraph<S>);
    /** A state from which the search for landmarks starts. */
    start: S;
    /** How many landmarks to pick. */
    count: number;
    /** Default: `"farthest"`. */
    selection?: "farthest" | "avoidance";
  });

  /** The landmarks in the order they were picked. */
  readonly landmarks: S[];

  /** A lower bound on the cost between two states; `Infinity` if there is no path. */
  lowerBound(from: S, to: S): number;

  /** The `heuristic` of a problem with this goal. */
  heuristicTo(target: S): LandmarkHeuristic<S>;

  /** The `backwardHeuristic` of a problem with this start. */
  heuristicFrom(source: S): LandmarkHeuristic<S>;

  /** Frees the memory. Without it, the garbage collector does so at some time. */
  free(): void;
}

/** A heuristic from {@link Landmarks}. Faster than a function. */
export class LandmarkHeuristic<S = any> {
  private constructor();

  /** The estimate for a state; `Infinity` if there is no path. */
  estimate(state: S): number;

  /** Another object with the same tables. */
  copy(): LandmarkHeuristic<S>;

  /** Frees the memory. Without it, the garbage collector does so at some time. */
  free(): void;
}

/**
 * A graph prepared for many exact queries. The costs cannot change afterwards.
 *
 * An implicit graph must be finite.
 */
export class ContractionHierarchy<G extends Graph = Graph> {
  constructor(
    settings: {
      graph: G;
      /** The longest detour to look for instead of a shortcut, in edges. Default: 16. */
      maxHops?: number;
      /** The most states to look at in the search for a detour. Default: 256. */
      maxSettled?: number;
    } & Seeds<G>,
  );

  /** The cheapest path. */
  query(query: Starts<StateOf<G>> & Goals<StateOf<G>>): Result<G>;

  /** The number of states. */
  readonly size: number;
  readonly shortcutCount: number;

  /** The position of a state in the order of importance; `undefined` if it is unknown. */
  rank(state: StateOf<G>): number | undefined;

  /** What a query from `state` can look at, with the costs from it. */
  forwardSearchSpace(state: StateOf<G>): { state: StateOf<G>; cost: number }[];

  /** What a query to `state` can look at, with the costs to it. */
  backwardSearchSpace(state: StateOf<G>): { state: StateOf<G>; cost: number }[];

  /** Frees the memory. Without it, the garbage collector does so at some time. */
  free(): void;
}

/** An implicit graph needs some states from which all others can be reached. */
export type Seeds<G extends Graph> = G extends ImplicitGraph
  ? { states: StateOf<G>[] }
  : { states?: undefined };

/**
 * Hierarchical A\*: a graph split into regions, for many fast queries.
 *
 * With `clusterSize` the regions are squares of a grid and paths can be a little too long. With
 * `regions` paths are the cheapest ones; regions should meet in few states, like rooms in
 * doors. An implicit graph must be finite.
 */
export class Hierarchy<G extends Graph = Graph> {
  constructor(
    settings:
      | {
          graph: G & GridGraph;
          /** The cells along a side of a square. */
          clusterSize: number;
          regions?: undefined;
        }
      | ({
          graph: G;
          /** The region of a state, a whole number from 0. Asked once per state. */
          regions: (state: StateOf<G>) => number;
          /** An admissible estimate of the cost between two states. */
          distance?: (from: StateOf<G>, to: StateOf<G>) => number;
          clusterSize?: undefined;
        } & Seeds<G>),
  );

  query(query: Starts<StateOf<G>> & { goal: StateOf<G> }, options?: Limits): Result<G>;

  /** Frees the memory. Without it, the garbage collector does so at some time. */
  free(): void;
}

/** A graph that the incremental planners can change. Its costs must be above 0. */
export type ChangingGraph = GridGraph | EdgeGraph;

export interface DynamicProblem<G extends ChangingGraph = ChangingGraph> {
  graph: G;
  goal: number;
  /**
   * A consistent estimate of the cost between two vertices. It must hold after every change.
   * Default: on a grid the distance without obstacles, else 0.
   */
  distance?: (from: number, to: number) => number;
}

/** What the incremental planners have in common. */
interface Planner {
  /** Repairs the last search and returns a path for the current costs. */
  compute(options?: Limits): PathResult<number>;

  /**
   * Sets the cost of the edge between two vertices of an {@link EdgeGraph}. `Infinity` removes
   * it, and a new edge is added. Parallel edges become one.
   */
  setCost(from: number, to: number, cost: number): void;

  /** Frees or blocks a cell of a {@link GridGraph}. */
  setFree(cell: number, free: boolean): void;

  /** The counters of every computation so far. */
  readonly stats: Stats;

  /** Frees the memory. Without it, the garbage collector does so at some time. */
  free(): void;
}

/**
 * Lifelong Planning A\*: the cheapest path between fixed ends while costs change. It has its
 * own copy of the graph, as all planners here: change the costs with its methods.
 */
export class LpaStar implements Planner {
  constructor(problem: DynamicProblem & Starts<number>);
  compute(options?: Limits): PathResult<number>;
  setCost(from: number, to: number, cost: number): void;
  setFree(cell: number, free: boolean): void;
  readonly stats: Stats;
  free(): void;
}

/** D\* Lite: the cheapest path to a fixed goal while costs change and the start moves. */
export class DStarLite implements Planner {
  constructor(problem: DynamicProblem & Starts<number>);
  compute(options?: Limits): PathResult<number>;

  /** Moves the start. Not possible with several starts. */
  moveStart(start: number): void;
  setCost(from: number, to: number, cost: number): void;
  setFree(cell: number, free: boolean): void;
  readonly stats: Stats;
  free(): void;
}

/** Anytime D\*: {@link DStarLite} with paths at most `weight` times the cheapest cost. */
export class AdStar implements Planner {
  constructor(problem: DynamicProblem & Starts<number>, options: { weight: Weight });
  compute(options?: Limits): PathResult<number>;

  /** Changes the weight for the next computations, usually to a lower one. */
  setWeight(weight: Weight): void;

  /** Moves the start. Not possible with several starts. */
  moveStart(start: number): void;
  setCost(from: number, to: number, cost: number): void;
  setFree(cell: number, free: boolean): void;
  readonly stats: Stats;
  free(): void;
}

/**
 * Real-time D\*: an agent that moves towards a goal while costs change, with a fixed number of
 * expansions per move.
 */
export class RealTimeDStar {
  constructor(
    problem: DynamicProblem & { start: number },
    options?: {
      /** The share of the expansions for the search around the agent. Default: 0.5. */
      localShare?: number;
    },
  );

  /**
   * Plans with at most `expansions` expansions and moves at most one edge:
   *
   * - `"arrived"`: the agent is at the goal and did not move.
   * - `"informed"`: it moved along a cheapest path.
   * - `"partial"`: it moved, but does not know a cheapest path yet.
   * - `"waiting"`: there is no way to the goal now, and it did not move.
   */
  step(expansions: number): "arrived" | "informed" | "partial" | "waiting";
  setCost(from: number, to: number, cost: number): void;
  setFree(cell: number, free: boolean): void;

  /** Where the agent is. */
  readonly position: number;
  readonly stats: Stats;

  /** Ends the run and returns the path of the agent. The object cannot be used afterwards. */
  intoTrial(): Trial<Path<number>>;

  /** Frees the memory. Without it, the garbage collector does so at some time. */
  free(): void;
}

/** A corner of a cell: `[0, 0]` is the top left corner of the grid. */
export type Corner = [x: number, y: number];

/**
 * Field D\*: a path at any angle across cells with different costs, while costs change and the
 * start moves. It runs between the corners of cells and crosses their edges anywhere.
 */
export class FieldDStar {
  constructor(problem: {
    /** As in {@link GridGraph}. */
    rows: string[];
    /** The cost per length in each cell, by row. Must be above 0 for free cells. Default: 1. */
    costs?: number[][];
    start: Corner;
    goal: Corner;
    /** No free cell ever costs less. Default: the lowest cost in the grid. */
    minCost?: number;
  });
  compute(options?: Limits): PathResult<[x: number, y: number]>;

  /** The cost that the search estimated for the path; `undefined` if there is no path. */
  interpolatedCost(): number | undefined;
  moveStart(start: Corner): void;

  /** Sets the cost per length in a cell, at least `minCost`. `Infinity` blocks the cell. */
  setCost(cell: [x: number, y: number], cost: number): void;

  /** The cost of a cell; `Infinity` if it is blocked or off the grid. */
  cost(cell: [x: number, y: number]): number;
  readonly start: Corner;
  readonly goal: Corner;
  readonly stats: Stats;

  /** Frees the memory. Without it, the garbage collector does so at some time. */
  free(): void;
}

/**
 * The table in which the real-time searches learn. Use one table for repeated trials with the
 * same graph and goals, and the agent gets better each time.
 *
 * After a function of a problem has thrown during a trial, the values mean nothing, and every
 * call throws the same error.
 */
export class LearnedHeuristic<S = any> {
  /** The heuristic for all states without a learned value, by the rules of a problem. */
  constructor(base?: {
    graph?: Graph;
    goal?: S;
    goals?: S[];
    heuristic?: Heuristic<S>;
  });

  /** The learned value of a state, else that of the base heuristic. `Infinity`: no way. */
  get(state: S): number;

  /** Sets a learned value. Returns `true` if it changed. */
  set(state: S, value: number): boolean;

  /** The learned value of a state, if there is one. */
  learned(state: S): number | undefined;

  /** The number of learned values. */
  readonly size: number;

  /** The learned values. */
  entries(): [state: S, value: number][];

  /** Forgets every learned value. */
  clear(): void;

  /** Another object with the same table. */
  copy(): LearnedHeuristic<S>;

  /** Frees the memory. Without it, the garbage collector does so at some time. */
  free(): void;
}

/**
 * One run of an agent from the start to a goal. The solution is the path it travelled. Pass a
 * limit: if no goal can be reached, an agent can walk around until the memory is full.
 */
export type Trial<P> = Outcome<P> & {
  trial: {
    /** Edges the agent travelled. */
    moves: number;
    /** Searches. Each is followed by at least one move. */
    steps: number;
    /** Learned values that changed. 0: the agent has nothing more to learn from this start. */
    updates: number;
    maxStepExpansions: number;
    maxStepUpdates: number;
  };
};

/** A {@link Trial} on a graph of type `G`. */
export type TrialResult<G extends Graph = Graph> = Trial<Solution<StateOf<G>, ActionOf<G>>>;

/** A problem with one start. The heuristic is the one of the table. */
export type RealTimeProblem<G extends Graph = Graph> = Problem<G> & { start: StateOf<G> };

export interface LookaheadOptions extends Limits {
  /** How many states the agent expands before it moves. */
  lookahead: number;
}

/** LRTA\*: looks at the next states only. */
export function lrtaStar<G extends Graph>(
  problem: RealTimeProblem<G>,
  table: LearnedHeuristic<StateOf<G>>,
  options?: Limits,
): TrialResult<G>;

/** RTA\*: like {@link lrtaStar}, for a single trial. */
export function rtaStar<G extends Graph>(
  problem: RealTimeProblem<G>,
  table: LearnedHeuristic<StateOf<G>>,
  options?: Limits,
): TrialResult<G>;

/** LSS-LRTA\*: A\* with a lookahead, then a thorough update of the table. */
export function lssLrtaStar<G extends Graph>(
  problem: RealTimeProblem<G>,
  table: LearnedHeuristic<StateOf<G>>,
  options: LookaheadOptions,
): TrialResult<G>;

/** RTAA\*: like {@link lssLrtaStar} with a faster, weaker update. */
export function rtaaStar<G extends Graph>(
  problem: RealTimeProblem<G>,
  table: LearnedHeuristic<StateOf<G>>,
  options: LookaheadOptions,
): TrialResult<G>;

/** Like {@link lssLrtaStar} with the limited-horizon Bellman update. */
export function lhbLrtaStar<G extends Graph>(
  problem: RealTimeProblem<G>,
  table: LearnedHeuristic<StateOf<G>>,
  options: LookaheadOptions,
): TrialResult<G>;

/** Like {@link lhbLrtaStar} with greedy best-first search as the lookahead. */
export function lhbGbfs<G extends Graph>(
  problem: RealTimeProblem<G>,
  table: LearnedHeuristic<StateOf<G>>,
  options: LookaheadOptions,
): TrialResult<G>;

/** Like {@link lhbLrtaStar} with batch weighted A\* as the lookahead. */
export function lhbBwaStar<G extends Graph>(
  problem: RealTimeProblem<G>,
  table: LearnedHeuristic<StateOf<G>>,
  options: LookaheadOptions & {
    weight: Weight;
    /** How many states to expand at once. */
    batch: number;
  },
): TrialResult<G>;

/**
 * The limited-horizon Bellman update around the start of the problem, without an agent.
 * Returns how many values changed.
 */
export function lhbUpdate<G extends Graph>(
  problem: RealTimeProblem<G>,
  table: LearnedHeuristic<StateOf<G>>,
  options: {
    /** The most states to expand. */
    expansions: number;
  },
): number;
