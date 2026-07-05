"""
LPP — Line Planning Problem with Column Generation (alpha-coverage variant)
============================================================================
Now with (arc, line)-indexed capacity constraints. Each passenger path
tracks which line it rides on each physical arc, and capacity is enforced
per (arc, line) pair. This ensures n_transfers is meaningful and that
passenger paths cannot opportunistically use any line covering an arc.

Reference: Borndoerfer, Groetschel, Pfetsch (2007).
Reference: Bertsimas, Ng, Yan (2021), Operations Research 69(4), 1118-1133.

This version is instrumented with detailed wall-clock timing: every major
phase (data load, graph build, DAG build, seeding, master solves, line
pricing, path pricing, final MIP, output writing) is timed and reported in
a summary table at the end, plus per-iteration timing during CG.

The passenger service network (the line-expanded graph used for pricing
passenger paths) is built and queried with python-igraph; all other graphs
(physical graph, directional DAGs) remain on networkx.

=== FREQ-TRANSFER ========================================================
This build adds a FREQUENCY-DEPENDENT TRANSFER PENALTY (item 1):

    pi_n,l(f_l) = PI_FLOOR + (TRANSFER_PENALTY - PI_FLOOR) / (1 + DELTA_FREQ * f_l)

i.e. a transfer onto line l costs the full fixed penalty TRANSFER_PENALTY
when that line's frequency is zero, and decays (with diminishing returns)
toward PI_FLOOR as the boarded line's frequency grows. The penalty is
ALWAYS in [PI_FLOOR, TRANSFER_PENALTY] and never explodes.

It is applied with a LAGGED (fixed-point) scheme: at the top of each CG
iteration the transfer-arc costs are recomputed from the PREVIOUS solve's
frequencies, so within an iteration the penalty is a constant. This keeps
passenger pricing exact (non-negative weights -> Dijkstra) and the master
linear. Optional damping blends old/new penalties to suppress oscillation.

The final MIP uses a FIXED-POINT loop (item: MIP approximation): solve,
recompute every path's tau_p from the resulting integer frequencies, and
re-solve, for a few rounds. The approximation gap (frozen-tau objective vs
true-tau objective at the final frequencies) is measured and reported.

Master switch: USE_FREQ_TRANSFER. When False, behaviour is identical to the
original constant-penalty model.
==========================================================================
"""

import gurobipy as gp
import networkx as nx
import pandas as pd
import math
import time
import igraph as ig
from collections import defaultdict
from gurobipy import GRB


# ---------------------------------------------------------------------------
# Parameters
# ---------------------------------------------------------------------------
F_MIN          = 30.0
F_MAX          = 400.0
COST_PER_HOUR  = 20.0
FIXED_COST     = 100.0
CAP_PER_TRIP   = 100

LAMBDA            = 0.997
TRANSFER_PENALTY  = 10
ALPHA             = 0.8
EPSILON           = 1e-12
MAX_CG_ITERATIONS = 10000


# Phantom cost placed on board/alight edges so the shortest-path search never
# uses a "line -> phys -> line" bounce to dodge a transfer penalty. A bounce
# costs 2*BOARD_ALIGHT_COST = TRANSFER_PENALTY + 2*BOARD_ALIGHT_MARGIN, which
# is strictly greater than a real transfer (TRANSFER_PENALTY), so the optimum
# never bounces (every shared-station line pair has a transfer edge). A valid
# journey boards once and alights once, so this phantom cost is NOT real
# travel time; decompose_expanded_path recovers tau_p from ride/transfer
# edges only and ignores board/alight cost entirely.
#
# === FREQ-TRANSFER ===
# With a frequency-dependent transfer penalty the transfer cost VARIES between
# PI_FLOOR and TRANSFER_PENALTY. The board/alight phantom cost must still beat
# the CHEAPEST possible transfer so that a line->phys->line bounce can never
# undercut a genuine transfer arc. The cheapest transfer is PI_FLOOR (attained
# as f -> infinity), so we size the board/alight phantom off PI_FLOOR, not the
# fixed penalty. See PI_FLOOR definition below; BOARD_ALIGHT_COST is set after
# it so the ordering 2*BOARD_ALIGHT_COST > (max transfer) still holds as well.
BOARD_ALIGHT_MARGIN = 1e-3

LINE_MAX_STOPS   = 10
LINE_MIN_STOPS   = 3
N_LINES_PER_ITER = 1

# ----- Column management (line dropping) -----
USE_LINE_DROPPING   = False
LINE_DROP_PATIENCE  = 40
LINE_DROP_INTERVAL  = 20
LINE_DROP_COOLDOWN  = 10
LINE_DROP_FREQ_TOL  = 1e-6

USE_DIRECTIONAL_PREPROCESSING = True

USE_REGION_BALANCE = True


# === FREQ-TRANSFER =========================================================
# Frequency-dependent transfer penalty (lagged fixed-point) parameters.
#
# USE_FREQ_TRANSFER  : master on/off switch. False -> original constant penalty.
# PI_FLOOR           : lower bound on the transfer penalty (penalty as f->inf).
#                      Must satisfy 0 <= PI_FLOOR <= TRANSFER_PENALTY.
# DELTA_FREQ         : how fast frequency buys the penalty down. The penalty
#                      always DECREASES as frequency INCREASES (toward PI_FLOOR).
#                      A larger DELTA_FREQ makes that decrease steeper, so the
#                      penalty gets close to PI_FLOOR after a smaller increase
#                      in frequency; a smaller DELTA_FREQ makes the decay gentler.
# TRANSFER_DAMPING   : theta in [0,1). New penalty = theta*old + (1-theta)*new.
#                      0 = no damping (use the freshly computed penalty). Raise
#                      toward ~0.5 only if iterations oscillate.
USE_FREQ_TRANSFER = True
PI_FLOOR          = 2.0
DELTA_FREQ        = 0.02
TRANSFER_DAMPING  = 0.0

# TRANSFER_FREQ_MODE : which line's frequency drives a transfer's penalty.
#   'outgoing' : penalty depends on the BOARDED (next) line's frequency only.
#                Classic waiting-for-the-next-bus interpretation.
#   'incoming' : penalty depends on the ALIGHTED (previous) line's frequency
#                only. A low-frequency incoming line worsens synchronisation.
#   'both'     : penalty depends on BOTH, combined as the half-and-half sum
#                0.5*pen(f_in) + 0.5*pen(f_out). This is additive (each leg
#                contributes) yet automatically bounded in
#                [PI_FLOOR, TRANSFER_PENALTY], so the board/alight phantom-cost
#                sizing and the no-bounce invariant remain valid with no resize.
TRANSFER_FREQ_MODE = 'outgoing'    # 'outgoing' | 'incoming' | 'both'

# Penalty value used when a transfer arc's boarded line has no frequency yet
# (line present in the graph but f not available). Equals the fixed penalty,
# consistent with "f = 0 -> full fixed penalty".
def transfer_penalty_for_freq(f):
    """Bounded, monotonically decreasing transfer penalty as a function of a
    single line's frequency f. transfer_penalty_for_freq(0) == TRANSFER_PENALTY
    and -> PI_FLOOR as f -> inf. Always in [PI_FLOOR, TRANSFER_PENALTY]."""
    if not USE_FREQ_TRANSFER:
        return float(TRANSFER_PENALTY)
    f = max(0.0, float(f))
    return PI_FLOOR + (TRANSFER_PENALTY - PI_FLOOR) / (1.0 + DELTA_FREQ * f)


def transfer_penalty_combined(f_in, f_out):
    """Penalty for a transfer that alights a line at frequency f_in and boards a
    line at frequency f_out, per TRANSFER_FREQ_MODE.

      'outgoing' -> pen(f_out)
      'incoming' -> pen(f_in)
      'both'     -> 0.5*pen(f_in) + 0.5*pen(f_out)

    All three are bounded in [PI_FLOOR, TRANSFER_PENALTY] (the 'both' case is a
    convex combination of two values in that interval, so it stays inside it),
    which keeps the no-bounce board/alight sizing valid for every mode.

    With the platform-node graph this total is SPLIT across two arcs
    (line->platform in-leg and platform->line out-leg) via plat_in_leg_cost and
    plat_out_leg_cost below; the two leg costs always sum to this value, so the
    cost a passenger pays per transfer is identical to this function."""
    if not USE_FREQ_TRANSFER:
        return float(TRANSFER_PENALTY)
    if TRANSFER_FREQ_MODE == 'outgoing':
        return transfer_penalty_for_freq(f_out)
    if TRANSFER_FREQ_MODE == 'incoming':
        return transfer_penalty_for_freq(f_in)
    if TRANSFER_FREQ_MODE == 'both':
        return 0.5 * transfer_penalty_for_freq(f_in) \
             + 0.5 * transfer_penalty_for_freq(f_out)
    raise ValueError(f"Unknown TRANSFER_FREQ_MODE: {TRANSFER_FREQ_MODE!r}")


# === FREQ-TRANSFER (platform legs) =========================================
# A transfer is represented as two arcs through a per-station platform node:
#   in-leg : (line, v, l_in)  -> (plat, v)     governed by l_in's frequency
#   out-leg: (plat, v)        -> (line, v, l_out)  governed by l_out's freq
# The penalty is split so that in_leg + out_leg == transfer_penalty_combined.
# Each leg depends on EXACTLY ONE line's frequency, which keeps the refresh
# index simple (one governing line per arc) and the refresh work O(k) per node.
#
# Split convention (matches transfer_penalty_combined):
#   'outgoing' : in-leg = 0,                 out-leg = pen(f_out)
#   'incoming' : in-leg = pen(f_in),         out-leg = 0
#   'both'     : in-leg = 0.5*pen(f_in),     out-leg = 0.5*pen(f_out)
# In 'outgoing'/'incoming' one leg is exactly 0; this is safe because the OTHER
# leg is always >= PI_FLOOR > 0, so any platform traversal (a transfer) costs at
# least PI_FLOOR and no zero-cost move through the platform is possible. As a
# belt-and-braces guard against zero-cost maneuvers in the shortest-path search,
# a tiny positive PLATFORM_EPS is added to EACH leg. It is negligible relative
# to ride times and penalties and cannot change which path is optimal, but it
# guarantees every leg arc is strictly positive.
PLATFORM_EPS = 0.000

def plat_in_leg_cost(f_in):
    """Cost of the line->platform in-leg (alighting line at frequency f_in)."""
    if not USE_FREQ_TRANSFER:
        # Constant-penalty model: put the whole fixed penalty on the in-leg and
        # zero on the out-leg (any split summing to TRANSFER_PENALTY works).
        return float(TRANSFER_PENALTY) + PLATFORM_EPS
    if TRANSFER_FREQ_MODE == 'outgoing':
        return 0.0 + PLATFORM_EPS
    if TRANSFER_FREQ_MODE == 'incoming':
        return transfer_penalty_for_freq(f_in) + PLATFORM_EPS
    if TRANSFER_FREQ_MODE == 'both':
        return 0.5 * transfer_penalty_for_freq(f_in) + PLATFORM_EPS
    raise ValueError(f"Unknown TRANSFER_FREQ_MODE: {TRANSFER_FREQ_MODE!r}")


def plat_out_leg_cost(f_out):
    """Cost of the platform->line out-leg (boarding line at frequency f_out)."""
    if not USE_FREQ_TRANSFER:
        return 0.0 + PLATFORM_EPS
    if TRANSFER_FREQ_MODE == 'outgoing':
        return transfer_penalty_for_freq(f_out) + PLATFORM_EPS
    if TRANSFER_FREQ_MODE == 'incoming':
        return 0.0 + PLATFORM_EPS
    if TRANSFER_FREQ_MODE == 'both':
        return 0.5 * transfer_penalty_for_freq(f_out) + PLATFORM_EPS
    raise ValueError(f"Unknown TRANSFER_FREQ_MODE: {TRANSFER_FREQ_MODE!r}")


# Now size the board/alight phantom cost. With platform legs, a transfer
# l_a -> l_b costs plat_in(l_a) + plat_out(l_b). The cheapest possible transfer
# is ~PI_FLOOR (+2*EPS); the most expensive is ~TRANSFER_PENALTY (+2*EPS). The
# line->phys->line "bounce" (using the physical endpoint node to change lines
# without paying a transfer) costs 2*BOARD_ALIGHT_COST. To guarantee the search
# never prefers a bounce over a real transfer, we need 2*BOARD_ALIGHT_COST to
# exceed the LARGEST real transfer, i.e. > TRANSFER_PENALTY. The classic sizing
# below satisfies this. (The platform legs and the phys board/alight arcs are
# disjoint: there is no phys<->plat arc, so the only phys-layer access is for
# journey endpoints.)
BOARD_ALIGHT_COST = TRANSFER_PENALTY / 2.0 + BOARD_ALIGHT_MARGIN


# ----- Final MIP fixed-point (tau_p refresh) parameters -----
# After CG, the MIP is solved over a fixed column pool. Each path's tau_p was
# frozen using the frequencies current at generation time. With a
# frequency-dependent penalty those values are stale once the MIP picks new
# frequencies. We therefore (optionally) recompute tau_p from the MIP's
# frequencies and re-solve, a few rounds, and report the approximation gap.
#
# MIP_FIXEDPOINT_ROUNDS : number of recompute+resolve rounds (>=1). 1 means
#                         "recompute once at converged LP freqs, solve once".
# MIP_FIXEDPOINT_TOL    : stop early if the integer line-opening set and the
#                         objective stop changing by more than this (relative).
USE_MIP_FIXEDPOINT    = True
MIP_FIXEDPOINT_ROUNDS = 3
MIP_FIXEDPOINT_TOL    = 1e-4


_DIRS = []
for k in range(8):
    angle = k * (2 * math.pi / 8)
    _DIRS.append((math.cos(angle), math.sin(angle)))
DIRECTIONS = _DIRS

DELTA = 0.0

CASE = 'small'   # 'small' | 'medium' | 'large' | 'full'

CASE_COUNTRIES = {
    'small':  {'NL', 'BE'},
    'medium': {'DE'},
    'large':  {'NL', 'BE', 'LU', 'DE', 'FR'},
    'full':   None,
}

DATA_DIR  = "C:\\Users\\Koen Groeneveld\\Desktop\\TU Delft\\Thesis\\koen-flix\\final network data\\"
LINES_DIR = "C:\\Users\\Koen Groeneveld\\Desktop\\TU Delft\\Thesis\\"


# ---------------------------------------------------------------------------
# SEEDING METHOD HANDLE
# ---------------------------------------------------------------------------
SEEDING_METHOD = 'nearest_neighbour'   # 'candidate' | 'nearest_neighbour'


# ===========================================================================
# TIMING INSTRUMENTATION
# ===========================================================================
class PhaseTimer:
    def __init__(self):
        self.totals = defaultdict(float)
        self.counts = defaultdict(int)
        self.t_start = None

    def start_wall(self):
        self.t_start = time.perf_counter()

    def phase(self, name):
        return _PhaseCtx(self, name)

    def add(self, name, dt):
        self.totals[name] += dt
        self.counts[name] += 1

    def report(self, title="TIMING SUMMARY"):
        grand = sum(self.totals.values())
        print(f"\n{'='*66}\n{title}\n{'='*66}")
        print(f"{'Phase':<30}{'Calls':>6}{'Total (s)':>15}{'%':>10}")
        print('-' * 66)
        for name in sorted(self.totals, key=lambda n: -self.totals[n]):
            t   = self.totals[name]
            pct = (100.0 * t / grand) if grand > 0 else 0.0
            print(f"{name:<30}{self.counts[name]:>6}{t:>15.3f}{pct:>9.1f}%")
        print('-' * 66)
        print(f"{'SUM OF PHASES':<30}{'':>6}{grand:>15.3f}{100.0:>9.1f}%")
        if self.t_start is not None:
            wall = time.perf_counter() - self.t_start
            print(f"{'WALL CLOCK (end-to-end)':<30}{'':>6}{wall:>15.3f}"
                  f"{'':>10}")
            untimed = wall - grand
            print(f"{'(untimed overhead)':<30}{'':>6}{untimed:>15.3f}"
                  f"{'':>10}")
        print('=' * 66)


class _PhaseCtx:
    def __init__(self, timer, name):
        self.timer, self.name = timer, name
    def __enter__(self):
        self.t0 = time.perf_counter()
        return self
    def __exit__(self, *exc):
        self.timer.add(self.name, time.perf_counter() - self.t0)
        return False


TIMER = PhaseTimer()


# ===========================================================================
# PART 1: DATA LOADING
# ===========================================================================
def load_data():
    print(f"Loading data (case = {CASE})...")
    if CASE not in CASE_COUNTRIES:
        raise ValueError(f"CASE must be one of {list(CASE_COUNTRIES)}")
    countries = CASE_COUNTRIES[CASE]

    lines_df = pd.read_excel(LINES_DIR + "final_candidate_lines.xlsx")
    edges_df = pd.read_excel(DATA_DIR  + "final_edges_with_returns.xlsx")
    nodes_df = pd.read_excel(DATA_DIR  + "final_nodes.xlsx")

    if countries is not None:
        nodes_df = nodes_df[nodes_df['country'].isin(countries)].copy()
    case_cities = set(nodes_df['city'])

    edges_df = edges_df[
        edges_df['city_o'].isin(case_cities) &
        edges_df['city_d'].isin(case_cities)
    ].copy()

    def _line_in_case(path_str):
        stops = [c.strip() for c in path_str.split('->')]
        return all(c in case_cities for c in stops)
    lines_df = lines_df[lines_df['path'].apply(_line_in_case)].copy()

    od_raw      = pd.read_excel(DATA_DIR + "final_OD_bus_demand.xlsx",
                                header=None)
    dest_cities = od_raw.iloc[1, 2:].tolist()
    orig_cities = od_raw.iloc[2:, 1].tolist()
    matrix      = od_raw.iloc[2:, 2:].values

    od_demand = {}
    for i, orig in enumerate(orig_cities):
        if str(orig) not in case_cities:
            continue
        for j, dest in enumerate(dest_cities):
            if str(dest) not in case_cities:
                continue
            try:
                val = float(matrix[i, j])
            except (ValueError, TypeError):
                val = 0.0
            if val > 0 and str(orig) != str(dest):
                od_demand[(str(orig), str(dest))] = val

    print(f"  Case countries                    : "
          f"{'all' if countries is None else sorted(countries)}")
    print(f"  Nodes in case                     : {len(nodes_df):,}")
    print(f"  Edges in case                     : {len(edges_df):,}")
    print(f"  Candidate lines (for seeding only): {len(lines_df):,}")
    print(f"  Non-zero OD pairs                 : {len(od_demand):,}")
    print(f"  Total demand                      : {sum(od_demand.values()):,.1f}")
    return lines_df, edges_df, nodes_df, od_demand


def build_physical_graph(edges_df):
    G = nx.DiGraph()
    for _, row in edges_df.iterrows():
        u, v   = row['city_o'], row['city_d']
        tau_uv = float(row['drive_time_min'])
        G.add_edge(u, v, tau=tau_uv)
        if not G.has_edge(v, u):
            G.add_edge(v, u, tau=tau_uv)
    return G


def parse_candidate_lines(lines_df):
    lines = {}
    for _, row in lines_df.iterrows():
        lid  = int(row['line_id'])
        path = [city.strip() for city in row['path'].split('->')]
        fwd_arcs = list(zip(path, path[1:]))
        lines[lid] = {
            'origin':       row['origin'],
            'destination':  row['destination'],
            'path':         path,
            'arcs':         fwd_arcs,
            'drive_time_h': float(row['drive_time_h']),
            'c_l':          float(row['drive_time_h']) * COST_PER_HOUR,
            'C_l':          FIXED_COST,
            'kappa_l':      CAP_PER_TRIP,
        }
    return lines


# ===========================================================================
# PART 1b: DIRECTIONAL PREPROCESSING
# ===========================================================================
def build_node_coords(nodes_df):
    return {row['city']: (float(row['lon']), float(row['lat']))
            for _, row in nodes_df.iterrows()}


def build_region_map(nodes_df):
    return {row['city']: str(row['country']) for _, row in nodes_df.iterrows()}


def line_balance_coeffs(line, region_of, regions):
    net = defaultdict(int)
    for (u, v) in line['arcs']:
        ru, rv = region_of.get(u), region_of.get(v)
        if ru is None or rv is None or ru == rv:
            continue
        net[ru] += 1
        net[rv] -= 1
    return {r: net[r] for r in regions if net.get(r, 0) != 0}


def build_directional_dags(G_phys, node_coords, directions, delta):
    dags = []
    for z in directions:
        zx, zy   = z
        z_norm   = math.sqrt(zx * zx + zy * zy)

        G_dag = nx.DiGraph()
        G_dag.add_nodes_from(G_phys.nodes())

        for u, v, data in G_phys.edges(data=True):
            ux, uy = node_coords[u]
            vx, vy = node_coords[v]
            dx, dy = vx - ux, vy - uy
            d_norm = math.sqrt(dx * dx + dy * dy)
            if d_norm < 1e-12:
                continue
            cosine = (dx * zx + dy * zy) / (d_norm * z_norm)
            if cosine >= delta:
                G_dag.add_edge(u, v, **data)

        dags.append(G_dag)
    return dags


def shortest_paths_in_dag(G_dag, weight, K_max, K_min):
    try:
        topo_order = list(nx.topological_sort(G_dag))
    except nx.NetworkXUnfeasible:
        return {}

    K_max_arcs = K_max - 1
    K_min_arcs = K_min - 1
    best = {}

    for source in G_dag.nodes():
        dp = {source: {0: (0.0, None)}}
        for u in topo_order:
            if u not in dp:
                continue
            for v in G_dag.successors(u):
                w_uv = weight[(u, v)]
                for k, (cost, _) in dp[u].items():
                    new_k    = k + 1
                    new_cost = cost + w_uv
                    if new_k > K_max_arcs:
                        continue
                    if v not in dp:
                        dp[v] = {}
                    cur = dp[v].get(new_k)
                    if cur is None or new_cost < cur[0]:
                        dp[v][new_k] = (new_cost, u)

        for target, target_dp in dp.items():
            if target == source:
                continue
            for k, (cost, _) in target_dp.items():
                if k < K_min_arcs:
                    continue
                path = [target]
                cur, layer = target, k
                while layer > 0:
                    _, prev = dp[cur][layer]
                    if prev is None:
                        break
                    path.append(prev)
                    cur = prev
                    layer -= 1
                path.reverse()
                if path[0] != source:
                    continue
                key = (source, target, k)
                if key not in best or cost < best[key][0]:
                    best[key] = (cost, path)
    return best


# ===========================================================================
# PART 2: THE LINE-EXPANDED GRAPH (igraph-backed) -- PLATFORM-NODE DESIGN
# ===========================================================================
# Transfers are NOT wired line-to-line (which is O(k^2) arcs at a k-line node).
# Instead each station v has a single PLATFORM node (plat, v). Each line that
# stops at v connects to the platform with two legs:
#     in-leg : (line, v, l) -> (plat, v)     [alight onto platform]
#     out-leg: (plat, v) -> (line, v, l)     [board from platform]
# A transfer l_a -> l_b at v is the two-hop path
#     (line,v,l_a) -> (plat,v) -> (line,v,l_b),
# so each line contributes only 2 legs per node (O(k) total, not O(k^2)).
#
# The (phys, v) node is kept SEPARATE and is used ONLY for journey endpoints
# (origin board, destination alight) via penalty-free board/alight arcs with a
# phantom BOARD_ALIGHT_COST that prevents the line->phys->line bounce. There is
# deliberately NO (phys,v)<->(plat,v) arc: the physical layer is reachable only
# at journey ends, the platform only mid-trip. This keeps endpoint boards
# penalty-free while every mid-trip line change pays a transfer.
#
# Penalty split: the in-leg carries plat_in_leg_cost(f_in) and the out-leg
# carries plat_out_leg_cost(f_out); the two always sum to
# transfer_penalty_combined(f_in, f_out), so a passenger pays exactly the
# intended per-transfer penalty. Each leg depends on EXACTLY ONE line's
# frequency (the line it touches), so the refresh index is one-governing-line
# -per-arc and refreshing a line touches only its own legs.
def make_empty_expanded_graph():
    H = {
        'g':         ig.Graph(directed=True),
        'node_id':   {},
        'name':      [],
        'kind':      [],          # 'ride'|'board'|'alight'|'plat_in'|'plat_out'
        'cost':      [],
        'phys':      [],
        'lid':       [],          # ride: line; plat_in/out: governing line
        '_pending_edges': [],
        '_dirty':    False,
        'board_eids_by_src':   defaultdict(list),
        'alight_eids_by_dst':  defaultdict(list),
        '_indexed_upto':       0,
        # --- platform-leg indices (one governing line per leg) ---
        # leg_eids           : all platform-leg edge ids (in and out)
        # eids_by_lid        : governing line id -> [leg eid]  (in OR out)
        # leg_is_out_by_eid  : eid -> True if out-leg (board), False if in-leg
        # _leg_indexed_upto  : how many edges already scanned into the indices
        'leg_eids':           [],
        'eids_by_lid':        defaultdict(list),
        'leg_is_out_by_eid':  {},
        '_leg_indexed_upto':  0,
    }
    return H, {}


def _get_node(H, key):
    idx = H['node_id'].get(key)
    if idx is None:
        idx = len(H['name'])
        H['node_id'][key] = idx
        H['name'].append(key)
    return idx


def _add_edge(H, src_key, dst_key, cost, kind, phys, lid):
    s = _get_node(H, src_key)
    d = _get_node(H, dst_key)
    H['_pending_edges'].append((s, d))
    H['kind'].append(kind)
    H['cost'].append(cost)
    H['phys'].append(phys)
    H['lid'].append(lid)
    H['_dirty'] = True


def _flush(H):
    if not H['_dirty']:
        return
    g = H['g']

    n_have = g.vcount()
    n_need = len(H['name'])
    if n_need > n_have:
        g.add_vertices(n_need - n_have)

    if H['_pending_edges']:
        g.add_edges(H['_pending_edges'])
        H['_pending_edges'] = []

    kind = H['kind']
    start = H['_indexed_upto']
    end   = len(kind)
    for eid in range(start, end):
        k = kind[eid]
        if k == 'board':
            H['board_eids_by_src'][g.es[eid].source].append(eid)
        elif k == 'alight':
            H['alight_eids_by_dst'][g.es[eid].target].append(eid)
    H['_indexed_upto'] = end

    # Index newly added platform legs by their single governing line.
    #   plat_in  : governed by H['lid'][eid] (alighting line), is_out = False
    #   plat_out : governed by H['lid'][eid] (boarding line),  is_out = True
    lid = H['lid']
    l_start = H['_leg_indexed_upto']
    for eid in range(l_start, end):
        k = kind[eid]
        if k == 'plat_in' or k == 'plat_out':
            gov = lid[eid]
            H['leg_eids'].append(eid)
            H['eids_by_lid'][gov].append(eid)
            H['leg_is_out_by_eid'][eid] = (k == 'plat_out')
    H['_leg_indexed_upto'] = end

    H['_dirty'] = False


def add_line_to_expanded_graph(H, station_lines, G_phys, lid, line, mu):
    """Add a line's ride / board / alight / platform-leg edges.

    Adds only THIS line's two platform legs per node (O(line length)); existing
    lines already have their own legs to the platform, so a transfer between the
    new line and any existing line is automatically available via (plat, v)
    without creating any line-to-line arc. Returns {lid} (only this line's legs
    were created, so only this line must be refreshed for the new legs to get
    correct current-frequency costs).

    `mu` is the (in_cost, out_cost) pair to stamp on the new legs, or a scalar
    applied to both; refresh_transfer_costs overwrites them from frequencies.
    """
    if isinstance(mu, (tuple, list)):
        mu_in, mu_out = float(mu[0]), float(mu[1])
    else:
        mu_in = mu_out = float(mu)

    for (u, v) in line['arcs']:
        tau_uv = G_phys[u][v]['tau']
        _add_edge(H, ('line', u, lid), ('line', v, lid),
                  cost=tau_uv, kind='ride', phys=(u, v), lid=lid)

    nodes_on_line = set(n for arc in line['arcs'] for n in arc)
    for v in nodes_on_line:
        # Journey-endpoint board/alight via the PHYSICAL node (penalty-free
        # phantom cost; prevents the line->phys->line bounce).
        _add_edge(H, ('phys', v), ('line', v, lid),
                  cost=BOARD_ALIGHT_COST, kind='board', phys=None, lid=None)
        _add_edge(H, ('line', v, lid), ('phys', v),
                  cost=BOARD_ALIGHT_COST, kind='alight', phys=None, lid=None)
        # Platform legs for THIS line (mid-trip transfers go through (plat,v)).
        _add_edge(H, ('line', v, lid), ('plat', v),
                  cost=mu_in, kind='plat_in', phys=None, lid=lid)
        _add_edge(H, ('plat', v), ('line', v, lid),
                  cost=mu_out, kind='plat_out', phys=None, lid=lid)
        station_lines.setdefault(v, set()).add(lid)

    return {lid}


# === FREQ-TRANSFER =========================================================
def read_frequencies(H, f_var):
    """Read the current frequency of every line that governs at least one
    platform leg, in ONE bulk Gurobi call. Returns {lid: float}."""
    lids = [l for l in H['eids_by_lid'].keys() if l in f_var]
    if not lids:
        return {}
    vars_ = [f_var[l] for l in lids]
    model = getattr(vars_[0], 'Model', None)
    if model is not None:
        xs = model.getAttr('X', vars_)
    else:
        xs = [v.X for v in vars_]
    return {l: float(x) for l, x in zip(lids, xs)}


def refresh_transfer_costs(H, cur_freq, prev_freq_by_lid=None,
                           force_all=False, force_lids=None, freq_tol=1e-9):
    """Recompute platform-leg costs from the CURRENT (lagged) frequencies.

    Each leg depends on exactly one governing line:
      - plat_out (board) leg of line l : cost = plat_out_leg_cost(f_l)
      - plat_in  (alight) leg of line l : cost = plat_in_leg_cost(f_l)
    A line's frequency change therefore refreshes only that line's own legs.

    cur_freq : {lid: float} read once in bulk by the caller (read_frequencies).
    prev_freq_by_lid : {lid: float} from last call; None => full refresh.
    force_all : refresh every leg (graph rebuild, or damping).
    force_lids: lines to refresh regardless of delta (lines added this iter).
    Returns the cur_freq dict (pass back next call). Mutates H['cost'].
    """
    if not USE_FREQ_TRANSFER:
        return {}
    _flush(H)
    cost = H['cost']
    is_out = H['leg_is_out_by_eid']

    def leg_cost(eid, f):
        return plat_out_leg_cost(f) if is_out[eid] else plat_in_leg_cost(f)

    theta = TRANSFER_DAMPING
    full = force_all or (theta > 0.0) or (prev_freq_by_lid is None)

    if full:
        for l, eids in H['eids_by_lid'].items():
            f = cur_freq.get(l, 0.0)
            for eid in eids:
                target = leg_cost(eid, f)
                if theta > 0.0:
                    cost[eid] = theta * cost[eid] + (1.0 - theta) * target
                else:
                    cost[eid] = target
        return dict(cur_freq)

    # Incremental: only lines whose frequency moved (or are forced).
    forced = set(force_lids or ())
    changed_lines = set(forced)
    for l, f in cur_freq.items():
        if l in changed_lines:
            continue
        f_old = prev_freq_by_lid.get(l)
        if f_old is None or abs(f - f_old) > freq_tol:
            changed_lines.add(l)

    if not changed_lines:
        return dict(cur_freq)

    n_legs = 0
    for l in changed_lines:
        f = cur_freq.get(l, 0.0)
        for eid in H['eids_by_lid'].get(l, ()):
            cost[eid] = leg_cost(eid, f)
            n_legs += 1

    # diagnostics
    H['_refresh_lines_changed_total'] = (
        H.get('_refresh_lines_changed_total', 0) + len(changed_lines))
    H['_refresh_edges_written_total'] = (
        H.get('_refresh_edges_written_total', 0) + n_legs)
    H['_refresh_calls'] = H.get('_refresh_calls', 0) + 1
    return dict(cur_freq)


def _base_weights(H, pi_arc_line):
    kind = H['kind']
    cost = H['cost']
    phys = H['phys']
    lid  = H['lid']
    get  = pi_arc_line.get

    weights = list(cost)
    for e in range(len(kind)):
        if kind[e] == 'ride':
            weights[e] = cost[e] - get((phys[e], lid[e]), 0.0)
    return weights


def _validate_phys_endpoints(H, vpath, src, dst):
    """A valid journey touches the PHYSICAL layer only at its endpoints (it
    boards at src and alights at dst). Platform nodes (plat, v) may be visited
    mid-journey (that is exactly a transfer). So we reject only intermediate
    PHYSICAL nodes, not platform nodes."""
    if not vpath or vpath[0] != src or vpath[-1] != dst:
        return False
    name = H['name']
    for idx in vpath[1:-1]:
        if name[idx][0] == 'phys':      # physical layer touched mid-journey
            return False
    return True


def shortest_paths_from_source(H, src, targets, weights, allow_negative):
    g   = H['g']
    algo = 'bellman_ford' if allow_negative else 'dijkstra'

    vpaths = g.get_shortest_paths(src, to=targets, weights=weights,
                                  mode='out', output='vpath',
                                  algorithm=algo)

    out = {}
    for tgt, vpath in zip(targets, vpaths):
        if _validate_phys_endpoints(H, vpath, src, tgt):
            out[tgt] = vpath
    return out


def shortest_path_in_expanded(H, s, t, pi_arc_line, weights=None):
    _flush(H)

    src = H['node_id'].get(('phys', s))
    dst = H['node_id'].get(('phys', t))
    if src is None or dst is None:
        return None, float('inf')

    if weights is None:
        weights = _base_weights(H, pi_arc_line)

    allow_negative = any(v != 0.0 for v in pi_arc_line.values())

    res = shortest_paths_from_source(H, src, [dst], weights, allow_negative)
    vpath = res.get(dst)
    if vpath is None:
        return None, float('inf')

    name = H['name']
    length = 0.0
    g = H['g']
    for i in range(len(vpath) - 1):
        eid = g.get_eid(vpath[i], vpath[i + 1])
        length += weights[eid]
    return [name[i] for i in vpath], length


def decompose_expanded_path(H, exp_path):
    """Decompose an expanded path into (arc, lid) ride segments and transfers.

    With the platform design a transfer is the two-hop pattern
        (line, v, l_in) -> (plat, v) -> (line, v, l_out),
    i.e. a 'plat_in' leg immediately followed by a 'plat_out' leg. We count one
    transfer per such platform traversal, recording the transfer node v, the
    incoming line l_in (governing line of the plat_in leg) and the outgoing/
    boarded line l_out (governing line of the plat_out leg).

    tau_p = ride time + sum of the platform-leg costs traversed (which equals
    ride time + sum of per-transfer combined penalties). ride_tau is ride time
    only, used by recompute_path_tau to re-apply penalties at new frequencies.
    Board/alight (phys-layer) arcs carry only the phantom cost and are excluded
    from tau_p, exactly as before.
    """
    if not exp_path:
        return None
    _flush(H)
    g       = H['g']
    node_id = H['node_id']
    kind    = H['kind']
    cost    = H['cost']
    phys    = H['phys']
    lid     = H['lid']

    tau_p, n_transfers = 0.0, 0
    ride_tau = 0.0
    phys_nodes = [exp_path[0][1]]
    arc_line_pairs = []
    transfer_nodes = []
    transfer_board_lids = []
    transfer_in_lids = []

    pending_in_lid = None      # governing line of a just-seen plat_in leg
    pending_plat_v = None      # the platform node v of that leg

    for a, b in zip(exp_path, exp_path[1:]):
        eid = g.get_eid(node_id[a], node_id[b])
        k = kind[eid]
        if k == 'ride':
            tau_p += cost[eid]
            ride_tau += cost[eid]
            arc_line_pairs.append((phys[eid], lid[eid]))
            phys_nodes.append(phys[eid][1])
        elif k == 'plat_in':
            # entering platform: remember the alighting line + platform node.
            tau_p += cost[eid] - PLATFORM_EPS      # <-- subtract EPS: it's a search-only guard
            pending_in_lid = lid[eid]
            pending_plat_v = b[1]          # b == ('plat', v)
        elif k == 'plat_out':
            # leaving platform: completes one transfer.
            tau_p += cost[eid] - PLATFORM_EPS      # <-- subtract EPS: it's a search-only guard
            n_transfers += 1
            transfer_nodes.append(pending_plat_v
                                if pending_plat_v is not None else b[1])
            transfer_in_lids.append(pending_in_lid)
            transfer_board_lids.append(lid[eid])   # boarded line
            pending_in_lid = None
            pending_plat_v = None
        # board/alight (phys) arcs: skip (phantom cost only, not real time)

    return {'nodes': phys_nodes,
            'arc_lines': arc_line_pairs,
            'tau_p': tau_p,
            'n_transfers': n_transfers,
            'transfer_nodes': transfer_nodes,
            'transfer_board_lids': transfer_board_lids,
            'transfer_in_lids': transfer_in_lids,
            'ride_tau': ride_tau}


# === FREQ-TRANSFER =========================================================
def recompute_path_tau(path_record, freq_by_lid):
    """Recompute a path's generalized travel time from given line frequencies,
    using transfer_penalty_combined per transfer (honours TRANSFER_FREQ_MODE).
    Ride time is the frozen 'ride_tau'; each transfer's penalty is re-evaluated
    from its incoming and outgoing lines' frequencies. Does not mutate."""
    if not USE_FREQ_TRANSFER:
        return path_record['tau_p']
    ride = path_record.get('ride_tau')
    if ride is None:
        return path_record['tau_p']
    out_lids = path_record.get('transfer_board_lids', [])
    in_lids  = path_record.get('transfer_in_lids')
    total = ride
    if in_lids is None:
        for l_out in out_lids:
            total += transfer_penalty_combined(freq_by_lid.get(l_out, 0.0),
                                               freq_by_lid.get(l_out, 0.0))
        return total
    for l_in, l_out in zip(in_lids, out_lids):
        f_in  = freq_by_lid.get(l_in, 0.0)
        f_out = freq_by_lid.get(l_out, 0.0)
        total += transfer_penalty_combined(f_in, f_out)
    return total


def transfer_breakdown(path_record, freq_by_lid):
    """=== FREQ-TRANSFER (diagnostic) ===
    Per-transfer detail for a path: incoming/outgoing line, their frequencies,
    each line's individual penalty, and the combined penalty applied. Note: the
    combined value equals plat_in_leg_cost(f_in)+plat_out_leg_cost(f_out) minus
    the two PLATFORM_EPS guards (the eps is a numerical guard, not real cost),
    so it matches transfer_penalty_combined exactly."""
    out_lids = path_record.get('transfer_board_lids', [])
    in_lids  = path_record.get('transfer_in_lids') or [None] * len(out_lids)
    nodes    = path_record.get('transfer_nodes') or [None] * len(out_lids)
    rows = []
    for node, l_in, l_out in zip(nodes, in_lids, out_lids):
        f_in  = freq_by_lid.get(l_in, 0.0)
        f_out = freq_by_lid.get(l_out, 0.0)
        rows.append({
            'node':      node,
            'in_lid':    l_in,
            'out_lid':   l_out,
            'f_in':      f_in,
            'f_out':     f_out,
            'pen_in':    transfer_penalty_for_freq(f_in),
            'pen_out':   transfer_penalty_for_freq(f_out),
            'combined':  transfer_penalty_combined(f_in, f_out),
        })
    return rows
# ===========================================================================
# PART 2b: SEED LINE SELECTION
# ===========================================================================
def build_nn_scaffold_lines(G_phys, node_coords, candidate_lines):
    import networkx as _nx

    nodes = list(G_phys.nodes())
    if not nodes:
        return set()

    def dist(a, b):
        ax, ay = node_coords[a]; bx, by = node_coords[b]
        return math.hypot(ax - bx, ay - by)

    unvisited = set(nodes)
    start = min(nodes, key=lambda n: (node_coords[n][1], node_coords[n][0]))
    order = [start]
    unvisited.discard(start)
    cur = start
    while unvisited:
        nxt = min(unvisited, key=lambda n: dist(cur, n))
        order.append(nxt)
        unvisited.discard(nxt)
        cur = nxt

    segments = []
    seg = [order[0]]
    seg_set = {order[0]}

    def close_segment():
        nonlocal seg, seg_set
        if len(seg) >= 2:
            segments.append(seg)
        seg = []
        seg_set = set()

    def push(node, prev):
        nonlocal seg, seg_set
        if not seg:
            seg = [node]; seg_set = {node}
            return
        if node in seg_set or len(seg) >= LINE_MAX_STOPS:
            close_segment()
            seg = [prev, node] if (prev is not None and
                                   G_phys.has_edge(prev, node)) else [node]
            seg_set = set(seg)
        else:
            seg.append(node); seg_set.add(node)

    for a, b in zip(order, order[1:]):
        if G_phys.has_edge(a, b):
            push(b, a)
        else:
            try:
                sp = _nx.shortest_path(G_phys, a, b, weight='tau')
            except _nx.NetworkXNoPath:
                close_segment()
                seg = [b]; seg_set = {b}
                continue
            prev = sp[0]
            for node in sp[1:]:
                push(node, prev)
                prev = node
    close_segment()

    next_lid = max(candidate_lines.keys(), default=-1) + 1
    seed_ids = set()
    seen = set()
    for chunk in segments:
        if len(chunk) < LINE_MIN_STOPS:
            continue
        if len(chunk) > LINE_MAX_STOPS:
            continue
        if len(set(chunk)) != len(chunk):
            continue
        key = tuple(chunk)
        if key in seen or tuple(reversed(chunk)) in seen:
            continue
        fwd_arcs = list(zip(chunk, chunk[1:]))
        if not all(G_phys.has_edge(u, v) for (u, v) in fwd_arcs):
            continue
        seen.add(key)

        drive_time_min = sum(G_phys[u][v]['tau'] for (u, v) in fwd_arcs)
        drive_time_h   = drive_time_min / 60.0
        candidate_lines[next_lid] = {
            'origin':       chunk[0],
            'destination':  chunk[-1],
            'path':         list(chunk),
            'arcs':         fwd_arcs,
            'drive_time_h': drive_time_h,
            'c_l':          drive_time_h * COST_PER_HOUR,
            'C_l':          FIXED_COST,
            'kappa_l':      CAP_PER_TRIP,
        }
        seed_ids.add(next_lid)
        next_lid += 1

    return seed_ids


def select_seed_lines_nn(candidate_lines, od_demand, G_phys, node_coords):
    print("\nSeeding via nearest-neighbour connected scaffold...")
    seed_ids = build_nn_scaffold_lines(G_phys, node_coords, candidate_lines)

    import networkx as _nx
    H = _nx.Graph()
    for lid in seed_ids:
        path = candidate_lines[lid]['path']
        H.add_edges_from(zip(path, path[1:]))
    od_nodes = set()
    for (s, t) in od_demand:
        od_nodes.add(s); od_nodes.add(t)

    missing = [c for c in od_nodes if c not in H]
    if missing:
        print(f"  WARNING: {len(missing)} OD node(s) not on any scaffold line: "
              f"{missing[:5]}{'...' if len(missing) > 5 else ''}")
    else:
        comps = list(_nx.connected_components(H))
        od_in_one = any(od_nodes <= comp for comp in comps)
        if od_in_one:
            print(f"  Scaffold connects all {len(od_nodes)} OD nodes "
                  f"in one component ({len(seed_ids)} lines).")
        else:
            print(f"  WARNING: OD nodes span {len(comps)} components; some "
                  f"OD pairs may be unroutable. Consider 'candidate' seeding.")

    print(f"  Seeded {len(seed_ids)} scaffold lines "
          f"(out of {len(candidate_lines)} total candidate lines).")
    return seed_ids


def select_seed_lines(candidate_lines, od_demand):
    print("\nSelecting seed lines (greedy set cover on the candidate pool)...")

    line_covers = {}
    for lid, line in candidate_lines.items():
        nodes_on_line = set(line['path'])
        line_covers[lid] = {(s, t) for (s, t) in od_demand
                            if s in nodes_on_line and t in nodes_on_line}

    uncovered_ods = set(od_demand.keys())
    seeded        = set()
    while uncovered_ods:
        best_lid, best_count = None, 0
        for lid, covers in line_covers.items():
            if lid in seeded:
                continue
            new_coverage = len(covers & uncovered_ods)
            if new_coverage > best_count:
                best_lid, best_count = lid, new_coverage
        if best_lid is None:
            break
        seeded.add(best_lid)
        uncovered_ods -= line_covers[best_lid]

    print(f"  After OD set cover : {len(seeded)} lines seeded, "
          f"{len(uncovered_ods)} OD pairs need transfers")

    needed_nodes = set()
    for (s, t) in uncovered_ods:
        needed_nodes.add(s)
        needed_nodes.add(t)

    seed_node_coverage = set()
    for lid in seeded:
        seed_node_coverage.update(candidate_lines[lid]['path'])

    missing_nodes = needed_nodes - seed_node_coverage
    while missing_nodes:
        best_lid, best_count = None, 0
        for lid, line in candidate_lines.items():
            if lid in seeded:
                continue
            n = len(set(line['path']) & missing_nodes)
            if n > best_count:
                best_lid, best_count = lid, n
        if best_lid is None:
            break
        seeded.add(best_lid)
        missing_nodes -= set(candidate_lines[best_lid]['path'])

    print(f"  After node coverage: {len(seeded)} lines total")
    print(f"  (out of {len(candidate_lines)} candidate lines)")
    return seeded


# ===========================================================================
# PART 3: THE MASTER LP
# ===========================================================================
def make_master(candidate_lines, od_demand, region_of=None):
    env = gp.Env()
    env.setParam('OutputFlag', 0)

    model = gp.Model("LPP_master_arc_line_cap", env=env)
    model.Params.Method = 1

    total_demand = sum(od_demand.values())

    state = {
        'model':           model,
        'candidate_lines': candidate_lines,
        'od_demand':       od_demand,
        'total_demand':    total_demand,
        'alpha':           ALPHA,
        'x_var':           {},
        'f_var':           {},
        'y_var':           {},
        'art_cov':         None,
        'path_data':       {},
        'flow_con':        {},
        'cov_con':         None,
        'cap_con':         {},
        'fmax_con':        {},
        'next_pid':        0,
        'next_lid':        max(candidate_lines.keys(), default=0) + 1,
        'region_of':       region_of or {},
        'balance_regions': [],
        'balance_con':     {},
        'unused_streak':   {},
        'protect_until':   {},
        'ever_dropped':    set(),
        'line_path_str':   {},
    }

    for (s, t), d in od_demand.items():
        flow_con = model.addLConstr(gp.LinExpr(), GRB.LESS_EQUAL, d,
                                    name=f"flow_{s}_{t}")
        state['flow_con'][(s, t)] = flow_con

    cov_con = model.addLConstr(gp.LinExpr(), GRB.GREATER_EQUAL,
                               ALPHA * total_demand, name="coverage")
    state['cov_con'] = cov_con

    BIG_M = 1e8
    col = gp.Column()
    col.addTerms(1.0, cov_con)
    art = model.addVar(lb=0.0, name="art_cov", obj=BIG_M, column=col)
    state['art_cov'] = art

    if USE_REGION_BALANCE and region_of:
        all_regions = sorted(set(region_of.values()))
        balance_regions = all_regions[:-1]
        state['balance_regions'] = balance_regions
        for r in balance_regions:
            con = model.addLConstr(gp.LinExpr(), GRB.EQUAL, 0.0,
                                   name=f"balance_{r}")
            state['balance_con'][r] = con

    return state


def add_line_to_master(state, lid, current_iter=0):
    if lid in state['x_var']:
        return
    line  = state['candidate_lines'][lid]
    model = state['model']

    path_str = ' -> '.join(line['path'])
    if path_str in state['ever_dropped']:
        print(f"      [column mgmt] re-adding previously-dropped line route "
              f"as l{lid}: {path_str}")

    x = model.addVar(lb=0.0, ub=1.0, name=f"x_{lid}",
                     obj=LAMBDA * line['C_l'])
    f = model.addVar(lb=0.0, ub=F_MAX, name=f"f_{lid}",
                     obj=LAMBDA * line['c_l'])
    state['x_var'][lid] = x
    state['f_var'][lid] = f

    state['unused_streak'][lid] = 0
    state['protect_until'][lid] = current_iter + LINE_DROP_COOLDOWN
    state['line_path_str'][lid] = path_str

    fmax = model.addLConstr(f - F_MAX * x, GRB.LESS_EQUAL, 0.0,
                            name=f"fmax_{lid}")
    state['fmax_con'][lid] = fmax

    for a in line['arcs']:
        key = (a, lid)
        if key not in state['cap_con']:
            cap = model.addLConstr(gp.LinExpr(), GRB.LESS_EQUAL, 0.0,
                                   name=f"cap_{a[0]}_{a[1]}_l{lid}")
            state['cap_con'][key] = cap
        model.chgCoeff(state['cap_con'][key], f, -line['kappa_l'])

    if state['balance_regions']:
        coeffs = line_balance_coeffs(line, state['region_of'],
                                     state['balance_regions'])
        for r, b in coeffs.items():
            model.chgCoeff(state['balance_con'][r], f, float(b))


def ensure_arc_line_cap(state, arc, lid):
    key = (arc, lid)
    if key in state['cap_con']:
        return
    model = state['model']
    cap = model.addLConstr(gp.LinExpr(), GRB.LESS_EQUAL, 0.0,
                           name=f"cap_{arc[0]}_{arc[1]}_l{lid}")
    state['cap_con'][key] = cap

    if lid in state['f_var']:
        line = state['candidate_lines'][lid]
        if arc in line['arcs']:
            model.chgCoeff(cap, state['f_var'][lid], -line['kappa_l'])


def add_path_to_master(state, path_record):
    s, t       = path_record['s'], path_record['t']
    arc_lines  = path_record['arc_lines']
    tau_p      = path_record['tau_p']

    for (arc, lid) in arc_lines:
        ensure_arc_line_cap(state, arc, lid)

    col = gp.Column()
    col.addTerms(1.0, state['flow_con'][(s, t)])
    col.addTerms(1.0, state['cov_con'])
    for (arc, lid) in arc_lines:
        col.addTerms(1.0, state['cap_con'][(arc, lid)])

    pid = state['next_pid']
    state['next_pid'] += 1
    y = state['model'].addVar(lb=0.0, name=f"y_{pid}",
                              obj=(1.0 - LAMBDA) * tau_p,
                              column=col)
    state['y_var'][pid]     = y
    state['path_data'][pid] = path_record
    return pid


def solve_master(state):
    state['model'].update()
    state['model'].optimize()
    if state['model'].Status != GRB.OPTIMAL:
        return None
    return state['model'].ObjVal


def get_duals(state):
    sigma = {st: c.Pi for st, c in state['flow_con'].items()}
    rho   = state['cov_con'].Pi
    pi    = {key: c.Pi for key, c in state['cap_con'].items()}
    return sigma, rho, pi


def get_balance_duals(state):
    return {r: c.Pi for r, c in state['balance_con'].items()}


# ===========================================================================
# COLUMN MANAGEMENT
# ===========================================================================
def update_line_usage(state):
    tol = LINE_DROP_FREQ_TOL
    for lid, fvar in state['f_var'].items():
        if fvar.X <= tol:
            state['unused_streak'][lid] = state['unused_streak'].get(lid, 0) + 1
        else:
            state['unused_streak'][lid] = 0


def _lines_to_drop(state, current_iter):
    drop = []
    for lid in list(state['x_var'].keys()):
        if current_iter < state['protect_until'].get(lid, 0):
            continue
        if state['unused_streak'].get(lid, 0) >= LINE_DROP_PATIENCE:
            drop.append(lid)
    return drop


def drop_unused_lines(state, G_phys, current_iter):
    drop_lids = _lines_to_drop(state, current_iter)
    if not drop_lids:
        return None

    drop_set = set(drop_lids)

    for lid in drop_lids:
        state['ever_dropped'].add(state['line_path_str'].get(
            lid, ' -> '.join(state['candidate_lines'][lid]['path'])))

    surviving_lids = [lid for lid in state['x_var'] if lid not in drop_set]

    surviving_paths = []
    n_paths_dropped = 0
    for pid, rec in state['path_data'].items():
        rides_dropped = any(lid in drop_set for (_arc, lid) in rec['arc_lines'])
        if rides_dropped:
            n_paths_dropped += 1
        else:
            surviving_paths.append(rec)

    new_H, new_station_lines = make_empty_expanded_graph()
    for lid in surviving_lids:
        add_line_to_expanded_graph(new_H, new_station_lines, G_phys, lid,
                                   state['candidate_lines'][lid],
                                   _initial_transfer_cost())
    _flush(new_H)

    _rebuild_master(state, surviving_lids, surviving_paths, current_iter)

    return new_H, new_station_lines, len(drop_lids), n_paths_dropped


def _rebuild_master(state, surviving_lids, surviving_paths, current_iter):
    saved_streak   = {lid: state['unused_streak'].get(lid, 0)
                      for lid in surviving_lids}
    saved_protect  = {lid: state['protect_until'].get(lid, 0)
                      for lid in surviving_lids}
    saved_pathstr  = {lid: state['line_path_str'].get(lid)
                      for lid in surviving_lids}
    ever_dropped   = set(state['ever_dropped'])
    next_lid       = state['next_lid']

    candidate_lines = state['candidate_lines']
    od_demand       = state['od_demand']
    region_of       = state['region_of']

    fresh = make_master(candidate_lines, od_demand, region_of=region_of)

    for lid in surviving_lids:
        add_line_to_master(fresh, lid, current_iter=current_iter)

    for rec in surviving_paths:
        add_path_to_master(fresh, rec)

    fresh['next_lid'] = next_lid
    fresh['ever_dropped'] = ever_dropped
    for lid in surviving_lids:
        fresh['unused_streak'][lid] = saved_streak.get(lid, 0)
        fresh['protect_until'][lid] = saved_protect.get(lid, 0)
        if saved_pathstr.get(lid) is not None:
            fresh['line_path_str'][lid] = saved_pathstr[lid]

    if 'seed_ids' in state:
        fresh['seed_ids'] = state['seed_ids']

    state.update(fresh)


# === FREQ-TRANSFER ===
def _initial_transfer_cost():
    """Transfer cost to stamp on newly created transfer edges before any
    frequency is known. With f = 0 the bounded penalty equals the fixed
    TRANSFER_PENALTY, which is the correct 'no service yet' value."""
    return transfer_penalty_for_freq(0.0)


# ===========================================================================
# PART 4: PRICING
# ===========================================================================
def price_passenger_paths(state, H_exp):
    t = time.perf_counter
    t_dual = t_search = t_dec = t_rc = 0.0

    a = t(); sigma, rho, pi = get_duals(state); t_dual += t() - a

    a = t()
    _flush(H_exp)
    base_weights = _base_weights(H_exp, pi)
    allow_negative = any(v != 0.0 for v in pi.values())
    t_dual += t() - a

    node_id = H_exp['node_id']
    name    = H_exp['name']
    g       = H_exp['g']

    dests_by_origin = defaultdict(list)
    for (s, t_) in state['od_demand']:
        dests_by_origin[s].append(t_)

    new_paths = []
    for s, dests in dests_by_origin.items():
        src = node_id.get(('phys', s))
        if src is None:
            continue
        tgt_idx = []
        idx_to_city = {}
        for t_ in dests:
            di = node_id.get(('phys', t_))
            if di is not None:
                tgt_idx.append(di)
                idx_to_city[di] = t_

        a = t()
        paths_by_tgt = shortest_paths_from_source(H_exp, src, tgt_idx,
                                                   base_weights, allow_negative)
        t_search += t() - a

        for di, vpath in paths_by_tgt.items():
            t_ = idx_to_city[di]
            exp_path = [name[i] for i in vpath]

            a = t(); rec = decompose_expanded_path(H_exp, exp_path); t_dec += t() - a
            if rec is None or not rec['arc_lines']:
                continue
            a = t()
            sum_pi = sum(pi.get(al, 0.0) for al in rec['arc_lines'])
            rc = (1.0 - LAMBDA) * rec['tau_p'] - sigma[(s, t_)] - rho - sum_pi
            t_rc += t() - a
            if rc < -EPSILON:
                rec['s'], rec['t'] = s, t_
                rec['reduced_cost'] = rc
                new_paths.append(rec)

    TIMER.add('pp: get_duals', t_dual)
    TIMER.add('pp: search', t_search)
    TIMER.add('pp: decompose', t_dec)
    TIMER.add('pp: reduced_cost', t_rc)
    return new_paths


def _compute_line_pricing_weights(state, G):
    _sigma, _rho, pi = get_duals(state)
    beta = get_balance_duals(state)

    coef_tau = LAMBDA * F_MAX * (COST_PER_HOUR / 60.0)
    coef_pi  = F_MAX * CAP_PER_TRIP

    pi_arc_min = {}
    for (arc, lid), val in pi.items():
        cur = pi_arc_min.get(arc)
        if cur is None or val < cur:
            pi_arc_min[arc] = val

    region_of       = state['region_of']
    balance_regions = set(state['balance_regions'])

    w = {}
    for (u, v) in G.edges():
        tau_uv = G[u][v]['tau']
        pi_uv  = pi_arc_min.get((u, v), 0.0)
        w_uv   = coef_tau * tau_uv + coef_pi * pi_uv

        if balance_regions:
            ru, rv = region_of.get(u), region_of.get(v)
            if ru != rv:
                if ru in balance_regions:
                    w_uv += -F_MAX * beta.get(ru, 0.0)
                if rv in balance_regions:
                    w_uv += F_MAX * beta.get(rv, 0.0)

        w[(u, v)] = w_uv
    return w


def construct_lines_dfs(state, G_phys):
    w = _compute_line_pricing_weights(state, G_phys)

    existing_paths = set()
    for lid in state['x_var']:
        existing_paths.add(tuple(state['candidate_lines'][lid]['path']))

    fixed_term    = LAMBDA * FIXED_COST
    best_per_pair = {}

    def dfs(source):
        stack = [(source, [source], 0.0, {source})]
        while stack:
            node, path, cost, visited = stack.pop()
            if len(path) >= LINE_MIN_STOPS and node != source:
                key = (source, node)
                prev = best_per_pair.get(key)
                if prev is None or cost < prev[0]:
                    best_per_pair[key] = (cost, list(path))
            if len(path) >= LINE_MAX_STOPS:
                continue
            for nbr in G_phys.successors(node):
                if nbr in visited:
                    continue
                new_cost = cost + w[(node, nbr)]
                stack.append((nbr, path + [nbr],
                              new_cost, visited | {nbr}))

    for s in G_phys.nodes():
        dfs(s)

    return _suggestions_from_pair_dict(best_per_pair, existing_paths,
                                       fixed_term, G_phys)


def construct_lines_dag(state, G_phys, directional_dags):
    fixed_term     = LAMBDA * FIXED_COST
    existing_paths = set()
    for lid in state['x_var']:
        existing_paths.add(tuple(state['candidate_lines'][lid]['path']))

    best_per_pair = {}

    for G_dag in directional_dags:
        w = _compute_line_pricing_weights(state, G_dag)
        results = shortest_paths_in_dag(G_dag, w, LINE_MAX_STOPS,
                                         LINE_MIN_STOPS)
        for (s, t, _k), (cost, path) in results.items():
            key = (s, t)
            prev = best_per_pair.get(key)
            if prev is None or cost < prev[0]:
                best_per_pair[key] = (cost, path)

    return _suggestions_from_pair_dict(best_per_pair, existing_paths,
                                       fixed_term, G_phys)


def _suggestions_from_pair_dict(best_per_pair, existing_paths,
                                 fixed_term, G_phys):
    suggestions = []
    seen_paths  = set()

    for (s, t), (arc_cost, path) in best_per_pair.items():
        path_tuple = tuple(path)
        if path_tuple in existing_paths:
            continue
        if path_tuple in seen_paths:
            continue
        rev = tuple(reversed(path))
        if rev in seen_paths:
            continue
        seen_paths.add(path_tuple)

        rc = fixed_term + arc_cost
        if rc < -EPSILON:
            fwd_arcs = list(zip(path, path[1:]))
            drive_time_min = sum(G_phys[u][v]['tau'] for (u, v) in fwd_arcs)
            drive_time_h   = drive_time_min / 60.0
            line_dict = {
                'origin':       s,
                'destination':  t,
                'path':         path,
                'arcs':         fwd_arcs,
                'drive_time_h': drive_time_h,
                'c_l':          drive_time_h * COST_PER_HOUR,
                'C_l':          FIXED_COST,
                'kappa_l':      CAP_PER_TRIP,
            }
            suggestions.append((rc, line_dict))

    suggestions.sort(key=lambda pair: pair[0])
    return suggestions[:N_LINES_PER_ITER]


def construct_lines(state, G_phys, directional_dags=None):
    if USE_DIRECTIONAL_PREPROCESSING:
        if directional_dags is None:
            raise RuntimeError("directional_dags must be provided when "
                               "USE_DIRECTIONAL_PREPROCESSING is True")
        return construct_lines_dag(state, G_phys, directional_dags)
    else:
        return construct_lines_dfs(state, G_phys)


# ===========================================================================
# PART 5: COLUMN GENERATION DRIVER
# ===========================================================================
def run_column_generation(candidate_lines, od_demand, G_phys, nodes_df):
    region_of = build_region_map(nodes_df)
    with TIMER.phase('cg: make_master'):
        state = make_master(candidate_lines, od_demand, region_of=region_of)
    H_exp, station_lines = make_empty_expanded_graph()

    if state['balance_regions']:
        print(f"\nRegion flow-balance: enforcing balanced frequencies for "
              f"regions {sorted(set(region_of.values()))} "
              f"({len(state['balance_regions'])} constraint row(s), "
              f"one dropped for dependency)")

    # === FREQ-TRANSFER ===
    if USE_FREQ_TRANSFER:
        print(f"\nFrequency-dependent transfer penalty ENABLED:")
        print(f"  pi(f) = {PI_FLOOR} + ({TRANSFER_PENALTY} - {PI_FLOOR}) / "
              f"(1 + {DELTA_FREQ}*f)   (lagged, damping theta={TRANSFER_DAMPING})")
        print(f"  pi(0) = {transfer_penalty_for_freq(0.0):.3f}, "
              f"pi(F_MAX={F_MAX}) = {transfer_penalty_for_freq(F_MAX):.3f}")
        print(f"  mode  = '{TRANSFER_FREQ_MODE}' "
              f"({'both lines (0.5*in+0.5*out)' if TRANSFER_FREQ_MODE=='both' else TRANSFER_FREQ_MODE+' line only'})")
    else:
        print(f"\nConstant transfer penalty = {TRANSFER_PENALTY}")

    directional_dags = None
    node_coords = None
    if USE_DIRECTIONAL_PREPROCESSING:
        with TIMER.phase('build_directional_dags'):
            node_coords      = build_node_coords(nodes_df)
            directional_dags = build_directional_dags(G_phys, node_coords,
                                                       DIRECTIONS, DELTA)
        n_arcs_full = G_phys.number_of_edges()
        n_arcs_dags = [d.number_of_edges() for d in directional_dags]
        print(f"\nDirectional preprocessing: built {len(directional_dags)} "
              f"DAGs from {n_arcs_full} arcs")
        print(f"  Arcs per DAG: min={min(n_arcs_dags)}, "
              f"max={max(n_arcs_dags)}, "
              f"avg={sum(n_arcs_dags)/len(n_arcs_dags):.1f}")

    with TIMER.phase('select_seed_lines'):
        if SEEDING_METHOD == 'nearest_neighbour':
            if node_coords is None:
                node_coords = build_node_coords(nodes_df)
            seed_ids = select_seed_lines_nn(candidate_lines, od_demand,
                                            G_phys, node_coords)
        elif SEEDING_METHOD == 'candidate':
            seed_ids = select_seed_lines(candidate_lines, od_demand)
        else:
            raise ValueError(f"Unknown SEEDING_METHOD: {SEEDING_METHOD!r}")

    state['next_lid'] = max(state['candidate_lines'].keys(), default=0) + 1

    with TIMER.phase('seed_lines_into_master'):
        for lid in seed_ids:
            add_line_to_master(state, lid)
            add_line_to_expanded_graph(H_exp, station_lines, G_phys, lid,
                                       candidate_lines[lid],
                                       _initial_transfer_cost())
    print(f"\nSeeded {len(seed_ids)} initial lines")

    n_seeded_paths = 0
    n_skipped      = 0
    pi_zero = {}
    with TIMER.phase('seed_passenger_paths'):
        for (s, t) in od_demand:
            exp_path, _ = shortest_path_in_expanded(H_exp, s, t, pi_zero)
            if exp_path is None:
                n_skipped += 1
                continue
            rec = decompose_expanded_path(H_exp, exp_path)
            if rec is None or not rec['arc_lines']:
                n_skipped += 1
                continue
            rec['s'] = s
            rec['t'] = t
            add_path_to_master(state, rec)
            n_seeded_paths += 1
    print(f"Seeded {n_seeded_paths} initial passenger paths "
          f"({n_skipped} unreachable in seed)")
    print(f"Coverage requirement: {ALPHA:.0%} of "
          f"{state['total_demand']:,.1f} = {ALPHA*state['total_demand']:,.1f}")
    print(f"Line construction: max {LINE_MAX_STOPS} stops, "
          f"up to {N_LINES_PER_ITER} new lines per iteration")
    print(f"Line-pricing strategy: "
          f"{'directional DAG preprocessing' if USE_DIRECTIONAL_PREPROCESSING else 'length-bounded DFS'}")

    print(f"\n{'='*86}")
    print(f"{'Iter':>4}  {'Master obj':>14}  {'+paths':>7}  "
          f"{'+lines':>7}  {'#paths':>7}  {'#lines':>7}  {'iter(s)':>9}")
    print('=' * 86)

    STAGNATION_PATIENCE = 1
    STAGNATION_REL_TOL  = 0.0
    prev_obj            = None
    stagnation_count    = 0

    prev_freq_cache = None   # === FREQ-TRANSFER === lid->freq from last refresh
                             # (None => first refresh does a full pass)

    converged = False
    n_constructed_total = 0
    for it in range(1, MAX_CG_ITERATIONS + 1):
        iter_t0 = time.perf_counter()

        with TIMER.phase('master_solve'):
            obj = solve_master(state)
        if obj is None:
            print(f"Master infeasible at iter {it}.")
            return None

        # === FREQ-TRANSFER ===
        # NOTE: transfer-arc costs are NOT refreshed here. The only consumer of
        # transfer costs is passenger-path pricing, which runs after line
        # pricing + the (possible) second master solve below. Line pricing
        # (construct_lines) works purely on the physical graph and never reads
        # transfer costs, so refreshing now would be wasted work (and would be
        # immediately superseded if a line is added and the master re-solved).
        # A single refresh is therefore done just before path pricing.

        if prev_obj is not None:
            rel_improvement = abs(prev_obj - obj) / max(abs(prev_obj), 1.0)
            if rel_improvement < STAGNATION_REL_TOL:
                stagnation_count += 1
            else:
                stagnation_count = 0
        prev_obj = obj

        with TIMER.phase('line_pricing'):
            new_lines_built = construct_lines(state, G_phys, directional_dags)
        with TIMER.phase('add_lines_into_master'):
            touched_after_add = set()   # === FREQ-TRANSFER ===
            for (rc, line_dict) in new_lines_built:
                new_lid = state['next_lid']
                state['next_lid'] += 1
                state['candidate_lines'][new_lid] = line_dict
                add_line_to_master(state, new_lid, current_iter=it)
                touched = add_line_to_expanded_graph(
                    H_exp, station_lines, G_phys, new_lid, line_dict,
                    _initial_transfer_cost())
                touched_after_add |= touched
                n_constructed_total += 1

        if new_lines_built:
            with TIMER.phase('master_solve'):
                obj = solve_master(state)
            if obj is None:
                print(f"Master infeasible at iter {it} after line addition.")
                return None

        # === FREQ-TRANSFER ===
        # Single refresh per iteration, right before path pricing, from the
        # most recent frequencies. force_lids covers transfer edges created by
        # any lines added this iteration (edges governed by steady-frequency
        # existing lines would otherwise keep their f=0 initial stamp).
        if USE_FREQ_TRANSFER:
            with TIMER.phase('refresh_transfer_costs'):
                cur_freq = read_frequencies(H_exp, state['f_var'])
                prev_freq_cache = refresh_transfer_costs(
                    H_exp, cur_freq, prev_freq_cache,
                    force_lids=touched_after_add)

        with TIMER.phase('path_pricing'):
            new_paths = price_passenger_paths(state, H_exp)
        with TIMER.phase('add_paths_into_master'):
            for rec in new_paths:
                add_path_to_master(state, rec)

        if USE_LINE_DROPPING:
            update_line_usage(state)
            n_dropped_lines = n_dropped_paths = 0
            if it % LINE_DROP_INTERVAL == 0:
                with TIMER.phase('drop_unused_lines'):
                    result = drop_unused_lines(state, G_phys, it)
                if result is not None:
                    H_exp, station_lines, n_dropped_lines, n_dropped_paths = result
                    # rebuilt graph -> transfer index reset; full refresh.
                    if USE_FREQ_TRANSFER:
                        cur_freq = read_frequencies(H_exp, state['f_var'])
                        prev_freq_cache = refresh_transfer_costs(
                            H_exp, cur_freq, None, force_all=True)
                    print(f"      [column mgmt] iter {it}: dropped "
                          f"{n_dropped_lines} unused line(s) and "
                          f"{n_dropped_paths} dependent path(s); rebuilt "
                          f"service network ({len(state['x_var'])} lines, "
                          f"{len(state['y_var'])} paths remain)")
                    with TIMER.phase('master_solve'):
                        obj = solve_master(state)
                    if obj is None:
                        print(f"Master infeasible at iter {it} after line "
                              f"dropping.")
                        return None

        iter_dt = time.perf_counter() - iter_t0
        print(f"{it:>4d}  {obj:>14,.2f}  {len(new_paths):>7d}  "
              f"{len(new_lines_built):>7d}  {len(state['y_var']):>7d}  "
              f"{len(state['x_var']):>7d}  {iter_dt:>9.3f}")

        if new_lines_built:
            for (rc, line_dict) in new_lines_built:
                path_str = ' -> '.join(line_dict['path'])
                print(f"      + line (rc={rc:,.2f}): {path_str}")

        if not new_paths and not new_lines_built:
            converged = True
            print(f"\nCG converged at iteration {it}")
            break

        if stagnation_count >= STAGNATION_PATIENCE:
            converged = True
            print(f"\nCG stopped due to stagnation at iteration {it} "
                  f"(no significant improvement for {STAGNATION_PATIENCE} "
                  f"iterations, rel tol = {STAGNATION_REL_TOL:.0e})")
            break

    if not converged:
        print(f"\nCG hit max iterations ({MAX_CG_ITERATIONS})")

    if state['art_cov'].X > 1e-4:
        print(f"\nWARNING: coverage artificial = {state['art_cov'].X:.1f}; "
              f"the network cannot reach {ALPHA:.0%} coverage even with "
              f"constructed lines.")

    print(f"\nLine breakdown:")
    print(f"  Seeded lines       : {len(seed_ids)}")
    print(f"  Constructed lines  : {n_constructed_total}")
    print(f"  Total in master    : {len(state['x_var'])}")

    # === FREQ-TRANSFER (diagnostic) ===
    # How much work the incremental transfer refresh actually did. If
    # edges_written/call is large relative to the total transfer-edge count,
    # the refresh is rewriting most of the graph each iteration (because many
    # line frequencies move when the master re-solves), and the lagged scheme
    # itself - not the indexing - is the cost.
    if USE_FREQ_TRANSFER and H_exp.get('_refresh_calls'):
        calls = H_exp['_refresh_calls']
        lc    = H_exp.get('_refresh_lines_changed_total', 0)
        ew    = H_exp.get('_refresh_edges_written_total', 0)
        n_tx  = len(H_exp['leg_eids'])
        print(f"\nTransfer-refresh diagnostics (incremental calls only):")
        print(f"  incremental refresh calls   : {calls}")
        print(f"  avg lines changed / call    : {lc / calls:,.1f}")
        print(f"  avg legs rewritten / call   : {ew / calls:,.1f}")
        print(f"  total platform legs (final) : {n_tx:,}")
        if n_tx:
            print(f"  avg fraction of legs / call : "
                  f"{(ew / calls) / n_tx:.1%}")

    state['seed_ids'] = seed_ids
    return state, H_exp


# ===========================================================================
# PART 6: FINAL MIP ON THE GENERATED COLUMNS
# ===========================================================================
def _build_and_solve_mip(state, od_demand, tau_override=None, verbose=True):
    """Build and solve the final MIP over the current column pool. If
    tau_override (dict pid->tau_p) is given, those travel times are used in the
    objective instead of the stored path_data tau_p. Returns a dict with the
    model, variable handles, and solution read-outs needed by the fixed-point
    loop. Does NOT write output files (the caller does that once, at the end).
    """
    candidate_lines = state['candidate_lines']
    open_line_ids   = list(state['x_var'].keys())
    paths           = state['path_data']
    total_demand    = sum(od_demand.values())

    paths_by_od       = {}
    paths_by_arc_line = {}
    for pid, p in paths.items():
        paths_by_od.setdefault((p['s'], p['t']), []).append(pid)
        for (arc, lid) in p['arc_lines']:
            paths_by_arc_line.setdefault((arc, lid), []).append(pid)

    def tau_of(pid):
        if tau_override is not None and pid in tau_override:
            return tau_override[pid]
        return paths[pid]['tau_p']

    env = gp.Env(); env.setParam('OutputFlag', 1 if verbose else 0)
    m = gp.Model("LPP_final_MIP_arc_line_cap", env=env)
    m.Params.TimeLimit = 30000
    m.Params.MIPGap   = 0.00
    m.Params.MIPFocus = 3
    m.Params.Symmetry = 2
    m.Params.Cuts     = 2

    y = m.addVars(paths.keys(), lb=0.0, name="y")
    f = m.addVars(open_line_ids, lb=0.0, ub=F_MAX, name="f")
    x = m.addVars(open_line_ids, vtype=GRB.BINARY, name="x")

    cost_term = gp.quicksum(
        candidate_lines[l]['C_l'] * x[l] + candidate_lines[l]['c_l'] * f[l]
        for l in open_line_ids)
    time_term = gp.quicksum(tau_of(pid) * y[pid] for pid in paths)
    m.setObjective(LAMBDA * cost_term + (1.0 - LAMBDA) * time_term,
                   GRB.MINIMIZE)

    for (s, t), d in od_demand.items():
        if (s, t) not in paths_by_od:
            continue
        m.addConstr(gp.quicksum(y[pid] for pid in paths_by_od[(s, t)]) <= d,
                    name=f"flow_{s}_{t}")

    m.addConstr(gp.quicksum(y[pid] for pid in paths) >= ALPHA * total_demand,
                name="coverage")

    for (arc, lid), pids in paths_by_arc_line.items():
        lhs = gp.quicksum(y[pid] for pid in pids)
        if (lid in open_line_ids
                and arc in candidate_lines[lid]['arcs']):
            rhs = candidate_lines[lid]['kappa_l'] * f[lid]
        else:
            rhs = 0
        m.addConstr(lhs <= rhs, name=f"cap_{arc[0]}_{arc[1]}_l{lid}")

    for l in open_line_ids:
        m.addConstr(f[l] <= F_MAX * x[l], name=f"fmax_{l}")
        m.addConstr(f[l] >= F_MIN * x[l], name=f"fmin_{l}")

    region_of       = state.get('region_of', {})
    balance_regions = state.get('balance_regions', [])
    for r in balance_regions:
        expr = gp.LinExpr()
        for l in open_line_ids:
            coeffs = line_balance_coeffs(candidate_lines[l], region_of, [r])
            b = coeffs.get(r, 0)
            if b != 0:
                expr.addTerms(float(b), f[l])
        m.addConstr(expr == 0.0, name=f"balance_{r}")

    m.optimize()

    if m.Status not in (GRB.OPTIMAL, GRB.TIME_LIMIT) or m.SolCount == 0:
        return None

    freq_by_lid = {l: f[l].X for l in open_line_ids}
    return {
        'model': m, 'x': x, 'f': f, 'y': y,
        'open_line_ids': open_line_ids,
        'paths_by_od': paths_by_od,
        'paths_by_arc_line': paths_by_arc_line,
        'freq_by_lid': freq_by_lid,
        'objective': m.ObjVal,
        'mip_gap': m.MIPGap if hasattr(m, 'MIPGap') else None,
        'status': m.Status,
        'tau_used': {pid: tau_of(pid) for pid in paths},
    }


def _true_objective_at_freqs(state, od_demand, sol, freq_by_lid):
    """Recompute the objective using TRUE tau_p evaluated at freq_by_lid, with
    the assignment (y) and frequencies from `sol`. This is the honest
    'measured' objective used to quantify the approximation gap."""
    candidate_lines = state['candidate_lines']
    paths           = state['path_data']
    x, f, y         = sol['x'], sol['f'], sol['y']
    open_line_ids   = sol['open_line_ids']

    cost_term = sum(candidate_lines[l]['C_l'] * x[l].X
                    + candidate_lines[l]['c_l'] * f[l].X
                    for l in open_line_ids)
    time_term = 0.0
    for pid in paths:
        true_tau = recompute_path_tau(paths[pid], freq_by_lid)
        time_term += true_tau * y[pid].X
    return LAMBDA * cost_term + (1.0 - LAMBDA) * time_term


def solve_final_mip(state, od_demand):
    print("\nSolving final MIP on generated columns...")

    candidate_lines = state['candidate_lines']
    paths           = state['path_data']
    total_demand    = sum(od_demand.values())
    seed_ids        = state.get('seed_ids', set())

    # === FREQ-TRANSFER === MIP fixed-point loop ----------------------------
    # Round 0: solve with stored (converged-LP) tau_p. Then, if enabled,
    # recompute tau_p from the integer frequencies and re-solve, repeating.
    tau_override = None
    prev_open_set = None
    prev_obj      = None
    sol           = None
    n_rounds = (MIP_FIXEDPOINT_ROUNDS
                if (USE_FREQ_TRANSFER and USE_MIP_FIXEDPOINT) else 1)

    gap_report = []   # (round, frozen_obj, true_obj)
    for rnd in range(n_rounds):
        with TIMER.phase('final_mip: build+solve'):
            sol = _build_and_solve_mip(state, od_demand,
                                       tau_override=tau_override,
                                       verbose=(rnd == 0))
        if sol is None:
            print("Final MIP infeasible.")
            return None

        freq_by_lid = sol['freq_by_lid']

        # Frozen-tau objective is what the MIP optimized this round; true-tau
        # objective re-evaluates path times at the resulting frequencies.
        frozen_obj = sol['objective']
        true_obj   = (_true_objective_at_freqs(state, od_demand, sol,
                                               freq_by_lid)
                      if USE_FREQ_TRANSFER else frozen_obj)
        gap_report.append((rnd, frozen_obj, true_obj))

        open_set = {l for l in sol['open_line_ids'] if sol['x'][l].X > 0.5}

        if USE_FREQ_TRANSFER and USE_MIP_FIXEDPOINT:
            print(f"  [MIP fixed-point] round {rnd}: "
                  f"obj(frozen)={frozen_obj:,.2f}  "
                  f"obj(true@f)={true_obj:,.2f}  "
                  f"|open|={len(open_set)}")

        # Convergence check on the integer set + objective.
        if prev_open_set is not None:
            same_set = (open_set == prev_open_set)
            rel = (abs(prev_obj - true_obj) / max(abs(prev_obj), 1.0)
                   if prev_obj is not None else 1.0)
            if same_set and rel < MIP_FIXEDPOINT_TOL:
                print(f"  [MIP fixed-point] converged at round {rnd} "
                      f"(stable line set, rel d-obj={rel:.2e})")
                break
        prev_open_set = open_set
        prev_obj      = true_obj

        # Prepare tau_override for the NEXT round from these frequencies.
        if USE_FREQ_TRANSFER and USE_MIP_FIXEDPOINT and rnd < n_rounds - 1:
            tau_override = {pid: recompute_path_tau(paths[pid], freq_by_lid)
                            for pid in paths}

    # ---- final read-out from the last solved `sol` ----
    x = sol['x']; f = sol['f']; y = sol['y']
    open_line_ids = sol['open_line_ids']
    paths_by_od   = sol['paths_by_od']
    freq_by_lid   = sol['freq_by_lid']
    m             = sol['model']

    open_lines = {l: f[l].X for l in open_line_ids if f[l].X > 1e-4}
    served     = sum(y[pid].X for pid in paths)
    total_cost = sum(candidate_lines[l]['C_l'] * x[l].X
                   + candidate_lines[l]['c_l'] * f[l].X
                   for l in open_line_ids)
    # Report travel time using TRUE tau at final frequencies when freq-transfer
    # is on; otherwise the stored tau_p.
    if USE_FREQ_TRANSFER:
        total_time = sum(recompute_path_tau(paths[pid], freq_by_lid) * y[pid].X
                         for pid in paths)
    else:
        total_time = sum(paths[pid]['tau_p'] * y[pid].X for pid in paths)
    total_xfer = sum(paths[pid]['n_transfers'] * y[pid].X for pid in paths)

    open_set    = set(open_lines.keys())
    open_seeded = open_set & seed_ids
    open_built  = open_set - seed_ids

    print("\n=== Final MIP solution ===")
    print(f"Objective         : {m.ObjVal:,.4f}")
    print(f"Total travel time : {total_time:,.2f}  (incl. transfer penalty)")
    print(f"Total line cost   : {total_cost:,.2f}")
    print(f"Open lines        : {len(open_lines):,} / {len(open_line_ids):,}")
    print(f"  from seed       : {len(open_seeded)}")
    print(f"  constructed     : {len(open_built)}")
    print(f"Total transfers   : {total_xfer:,.1f}")
    print(f"Demand served     : {served:,.1f} / {total_demand:,.1f}  "
          f"({served/total_demand:.1%})")
    print(f"  Required share  : {ALPHA:.0%}")

    # === FREQ-TRANSFER === approximation gap report
    if USE_FREQ_TRANSFER and USE_MIP_FIXEDPOINT and gap_report:
        print("\n=== MIP approximation gap (frozen-tau vs true-tau@f) ===")
        print(f"  {'round':>5}  {'obj(frozen)':>16}  {'obj(true@f)':>16}  "
              f"{'abs gap':>14}  {'rel gap':>10}")
        for (rnd, fo, to) in gap_report:
            ag = to - fo
            rg = ag / max(abs(to), 1.0)
            print(f"  {rnd:>5}  {fo:>16,.2f}  {to:>16,.2f}  "
                  f"{ag:>14,.2f}  {rg:>10.2%}")
        final_round = gap_report[-1]
        print(f"  Final measured approximation gap: "
              f"{final_round[2] - final_round[1]:,.2f} "
              f"({(final_round[2]-final_round[1])/max(abs(final_round[2]),1.0):.2%} "
              f"of true objective)")

    od_service = {}
    for (s, t), pids in paths_by_od.items():
        served_w = sum(y[pid].X for pid in pids)
        od_service[(s, t)] = (served_w, od_demand[(s, t)])
    fully   = sum(1 for s_w, d_w in od_service.values() if s_w >= d_w - 1e-4)
    partial = sum(1 for s_w, d_w in od_service.values()
                  if 1e-4 < s_w < d_w - 1e-4)
    none    = sum(1 for s_w, d_w in od_service.values() if s_w <= 1e-4)
    print(f"OD pairs served fully / partially / not at all: "
          f"{fully} / {partial} / {none}")

    active_paths = [(pid, y[pid].X) for pid in paths if y[pid].X > 1e-4]
    active_paths.sort(key=lambda p: -p[1])

    print(f"\nActive passenger paths (y > 0): {len(active_paths)}")
    for pid, flow in active_paths:
        p = paths[pid]
        p_str = ' -> '.join(p['nodes'])
        line_seq = []
        for (arc, lid) in p['arc_lines']:
            if not line_seq or line_seq[-1] != lid:
                line_seq.append(lid)
        line_str = ' -> '.join(f"l{lid}" for lid in line_seq)
        tau_show = (recompute_path_tau(p, freq_by_lid)
                    if USE_FREQ_TRANSFER else p['tau_p'])
        print(f"  y={flow:>10,.2f}  "
              f"({p['s']} -> {p['t']}, {p['n_transfers']} transfers)  "
              f"  tau_p={tau_show:>7.2f}  "
              f"path: {p_str}  "
              f"lines: {line_str}")

        # === FREQ-TRANSFER (diagnostic) ===
        # For every path that actually transfers, print the frequencies of the
        # incoming and outgoing line at each transfer and how the penalty was
        # computed, so the transfer wiring can be verified by hand. ride_tau +
        # sum(combined penalties) should equal tau_p above.
        if USE_FREQ_TRANSFER and p['n_transfers'] > 0:
            rows = transfer_breakdown(p, freq_by_lid)
            pen_sum = 0.0
            for r in rows:
                pen_sum += r['combined']
                if TRANSFER_FREQ_MODE == 'both':
                    detail = (f"0.5*pen_in({r['pen_in']:.3f}) + "
                              f"0.5*pen_out({r['pen_out']:.3f}) = "
                              f"{r['combined']:.3f}")
                elif TRANSFER_FREQ_MODE == 'incoming':
                    detail = f"pen_in({r['pen_in']:.3f}) = {r['combined']:.3f}"
                else:  # outgoing
                    detail = f"pen_out({r['pen_out']:.3f}) = {r['combined']:.3f}"
                print(f"        @ {r['node']}: "
                      f"in l{r['in_lid']} (f={r['f_in']:.3f}) -> "
                      f"out l{r['out_lid']} (f={r['f_out']:.3f})   "
                      f"penalty: {detail}")
            check = p.get('ride_tau', float('nan')) + pen_sum
            ok = (abs(check - tau_show) < 1e-6)
            print(f"        check: ride_tau({p.get('ride_tau', float('nan')):.3f})"
                  f" + transfers({pen_sum:.3f}) = {check:.3f}"
                  f"  {'OK' if ok else '<-- MISMATCH vs tau_p'}")

    region_of = state.get('region_of', {})
    active_lines = sorted(open_lines.items(), key=lambda kv: -kv[1])
    print(f"\nChosen lines (f > 0): {len(active_lines)}")
    for lid, freq in active_lines:
        ln       = candidate_lines[lid]
        path_str = ' -> '.join(ln['path'])
        source   = 'seed' if lid in seed_ids else 'constructed'
        n_stops  = len(ln['path'])
        print(f"  f={freq:>10,.2f}  "
              f"(l{lid}: {ln['origin']} -> {ln['destination']}, "
              f"{n_stops} stops, {source})  "
              f"  drive={ln['drive_time_h']:>6.2f}h  "
              f"path: {path_str}")

    if region_of:
        print("\nRegion border-crossing balance (out - in, freq-weighted):")
        all_regions = sorted(set(region_of.values()))
        for r in all_regions:
            net = 0.0
            for lid, freq in open_lines.items():
                coeffs = line_balance_coeffs(candidate_lines[lid],
                                             region_of, [r])
                net += coeffs.get(r, 0) * freq
            flag = "" if abs(net) < 1e-4 else "   <-- NOT balanced"
            print(f"  region {r}: net = {net:>12,.4f}{flag}")

    with TIMER.phase('write_outputs'):
        line_records = []
        for lid, freq in open_lines.items():
            ln = candidate_lines[lid]
            line_records.append({
                'line_id':     lid,
                'origin':      ln['origin'],
                'destination': ln['destination'],
                'path':        ' -> '.join(ln['path']),
                'frequency':   round(freq, 4),
                'source':      'seed' if lid in seed_ids else 'constructed',
            })
        pd.DataFrame(line_records).sort_values('frequency', ascending=False)\
            .to_excel('cg_alpha_open_lines.xlsx', index=False)

        path_records = []
        for pid in paths:
            if y[pid].X > 1e-4:
                p = paths[pid]
                tau_out = (recompute_path_tau(p, freq_by_lid)
                           if USE_FREQ_TRANSFER else p['tau_p'])
                path_records.append({
                    'origin':      p['s'],
                    'destination': p['t'],
                    'path':        ' -> '.join(p['nodes']),
                    'tau_p':       tau_out,
                    'n_transfers': p['n_transfers'],
                    'flow':        y[pid].X,
                    'lines':       ' -> '.join(
                        f"l{lid}" for lid in
                        [lid for (a, lid) in p['arc_lines']]),
                })
        pd.DataFrame(path_records).to_excel('cg_alpha_passenger_paths.xlsx',
                                            index=False)

        od_records = []
        for (s, t), (served_w, d_w) in od_service.items():
            od_records.append({
                'origin':       s,
                'destination':  t,
                'demand':       d_w,
                'served':       served_w,
                'service_pct':  served_w / d_w if d_w > 0 else 0.0,
            })
        pd.DataFrame(od_records).sort_values('service_pct')\
            .to_excel('cg_alpha_od_service.xlsx', index=False)

    print("\nSaved cg_alpha_open_lines.xlsx, cg_alpha_passenger_paths.xlsx, "
          "cg_alpha_od_service.xlsx")

    return {
        'objective':   m.ObjVal,
        'total_cost':  total_cost,
        'total_time':  total_time,
        'served':      served,
        'open_lines':  open_lines,
        'mip_gap':     m.MIPGap if hasattr(m, 'MIPGap') else None,
        'status':      m.Status,
    }


# ===========================================================================
# MAP THE OPEN LINES
# ===========================================================================
def plot_open_lines(nodes_df):
    import matplotlib.pyplot as plt
    import contextily as cx

    LINES_FILE = "cg_alpha_open_lines.xlsx"
    lines_out  = pd.read_excel(LINES_FILE)

    def lonlat_to_webmerc(lon, lat):
        R = 6378137.0
        x = R * math.radians(lon)
        y = R * math.log(math.tan(math.pi / 4 + math.radians(lat) / 2))
        return x, y

    coord = {row['city']: lonlat_to_webmerc(row['lon'], row['lat'])
             for _, row in nodes_df.iterrows()}

    fig, ax = plt.subplots(figsize=(11, 11))

    xs_all = [coord[c][0] for c in nodes_df['city']]
    ys_all = [coord[c][1] for c in nodes_df['city']]
    ax.scatter(xs_all, ys_all, s=10, color='black', zorder=3, alpha=0.4)

    max_freq = lines_out['frequency'].max() if len(lines_out) else 1.0
    cmap     = plt.get_cmap('tab20')

    for i, row in lines_out.iterrows():
        cities = [c.strip() for c in row['path'].split('->')]
        pts    = [coord[c] for c in cities if c in coord]
        if len(pts) < 2:
            continue
        xs, ys = zip(*pts)
        width  = 1.0 + 4.0 * (row['frequency'] / max_freq)
        color  = cmap(i % 20)
        ax.plot(xs, ys, color=color, linewidth=width, alpha=0.8, zorder=4)

        for (x0, y0), (x1, y1) in zip(pts[:-1], pts[1:]):
            mx, my = (x0 + x1) / 2, (y0 + y1) / 2
            dx, dy = x1 - x0, y1 - y0
            ax.annotate('',
                        xy=(mx + dx * 0.05, my + dy * 0.05),
                        xytext=(mx - dx * 0.05, my - dy * 0.05),
                        arrowprops=dict(arrowstyle='-|>',
                                        color=color,
                                        lw=width * 0.7,
                                        mutation_scale=15),
                        zorder=5)

    endpoints = set()
    for _, row in lines_out.iterrows():
        endpoints.add(row['origin'])
        endpoints.add(row['destination'])
    for city in endpoints:
        if city in coord:
            x, y = coord[city]
            ax.annotate(city, (x, y), fontsize=8, xytext=(4, 4),
                        textcoords='offset points', zorder=5,
                        bbox=dict(boxstyle='round,pad=0.2',
                                  facecolor='white', edgecolor='none',
                                  alpha=0.7))

    cx.add_basemap(ax, source=cx.providers.CartoDB.Positron, zoom=8)

    ax.set_axis_off()
    ax.set_title(f'Opened lines ({len(lines_out)} total)', fontsize=13)
    plt.tight_layout()
    plt.show()


# ===========================================================================
# ENTRY POINT
# ===========================================================================
if __name__ == "__main__":
    TIMER.start_wall()

    with TIMER.phase('load_data'):
        lines_df, edges_df, nodes_df, od_demand = load_data()
    with TIMER.phase('build_physical_graph'):
        G_phys = build_physical_graph(edges_df)
    with TIMER.phase('parse_candidate_lines'):
        candidate_lines = parse_candidate_lines(lines_df)

    result = run_column_generation(candidate_lines, od_demand, G_phys, nodes_df)
    state, H_exp = result

    solve_final_mip(state, od_demand)

    TIMER.report()

    with TIMER.phase('plot_open_lines'):
        plot_open_lines(nodes_df)