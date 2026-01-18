import random
import numpy as np
import pandas as pd
import gurobipy as gp
from gurobipy import GRB
import sys
import io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')


def generate_data_hybrid(difficulty="medium", seed=42):
    random.seed(seed)
    np.random.seed(seed)

    # Sets
    parts = ['P1', 'P2', 'P3', 'P4', 'P5']
    periods = list(range(4))
    scenarios = ['Low', 'High']
    locations = ['Center', 'Station1', 'Station2']
    repair_shops = ['Shop1', 'Shop2']
    transfer_arcs = [(0, 1), (1, 0), (0, 2), (2, 0), (1, 2), (2, 1)]
    critical_items = [2, 3, 4]

    n_parts = len(parts)
    n_periods = len(periods)
    n_scenarios = len(scenarios)
    n_locations = len(locations)
    n_shops = len(repair_shops)
    n_arcs = len(transfer_arcs)

    data = {
        'parts': parts, 'periods': periods, 'scenarios': scenarios,
        'locations': locations, 'repair_shops': repair_shops,
        'transfer_arcs': transfer_arcs, 'critical_items': critical_items,
        'n_parts': n_parts, 'n_periods': n_periods, 'n_scenarios': n_scenarios,
        'n_locations': n_locations, 'n_shops': n_shops, 'n_arcs': n_arcs,
    }

    data['prob'] = {'Low': 0.6, 'High': 0.4}

    diff = {
        "easy":   {"demand_scale": 0.8, "budget_mult": 1.4,  "cap_mult": 1.4,
                   "service_level": 0.85, "max_aog": 0.15, "scrap_base": 0.05},
        "medium": {"demand_scale": 1.0, "budget_mult": 1.25, "cap_mult": 1.25,
                   "service_level": 0.90, "max_aog": 0.10, "scrap_base": 0.08},
        "hard":   {"demand_scale": 1.2, "budget_mult": 1.1,  "cap_mult": 1.1,
                   "service_level": 0.95, "max_aog": 0.05, "scrap_base": 0.12},
    }[difficulty]

    part_char = {
        'P1':  {"criticality": "medium", "base_demand": 10, "cost_range": (20000, 35000)},
        'P2':  {"criticality": "medium", "base_demand": 12, "cost_range": (10000, 20000)},
        'P3':  {"criticality": "high",   "base_demand": 8,  "cost_range": (25000, 40000)},
        'P4':  {"criticality": "high",   "base_demand": 9,  "cost_range": (30000, 45000)},
        'P5':  {"criticality": "high",   "base_demand": 11, "cost_range": (35000, 50000)},
    }

    # Demand generation
    data['demand'] = np.zeros((n_parts, n_locations, n_periods, n_scenarios), dtype=int)
    scen_mult = {'Low': 0.85, 'High': 1.15}
    loc_mult = [1.5, 1.0, 0.8]

    for i, p in enumerate(parts):
        base = part_char[p]["base_demand"] * diff["demand_scale"]
        for l in range(n_locations):
            for t in range(n_periods):
                for s, sc in enumerate(scenarios):
                    mean_demand = base * loc_mult[l] * scen_mult[sc]
                    data['demand'][i, l, t, s] = max(1, int(np.random.poisson(mean_demand)))

    # Lead times (scenario-dependent as per PDF)
    data['L_reg'] = np.zeros((n_parts, n_locations, n_scenarios), dtype=int)
    data['L_exp'] = np.zeros((n_parts, n_locations, n_scenarios), dtype=int)
    data['L_rep'] = np.zeros((n_parts, n_locations, n_scenarios), dtype=int)
    data['L_tr']  = np.zeros((n_arcs, n_scenarios), dtype=int)

    for i in range(n_parts):
        for l in range(n_locations):
            for s in range(n_scenarios):
                if s == 0:
                    data['L_reg'][i, l, s] = 2
                    data['L_exp'][i, l, s] = 0
                    data['L_rep'][i, l, s] = 1
                else:
                    data['L_reg'][i, l, s] = 3
                    data['L_exp'][i, l, s] = 0
                    data['L_rep'][i, l, s] = 2

    for arc_idx in range(n_arcs):
        data['L_tr'][arc_idx, 0] = 0
        data['L_tr'][arc_idx, 1] = 0

    data['p_scr'] = np.zeros((n_parts, n_scenarios))
    for i in range(n_parts):
        data['p_scr'][i, 0] = diff["scrap_base"]
        data['p_scr'][i, 1] = diff["scrap_base"] * 1.5

    data['rho'] = np.ones(n_parts)

    data['c_buy'] = np.zeros(n_parts)
    for i, p in enumerate(parts):
        lo, hi = part_char[p]["cost_range"]
        data['c_buy'][i] = random.randint(lo, hi)

    data['K_buy'] = data['c_buy'] * np.random.uniform(0.04, 0.08, n_parts)
    data['c_exp'] = data['c_buy'] * np.random.uniform(0.10, 0.20, n_parts)
    data['c_rep'] = data['c_buy'] * np.random.uniform(0.20, 0.35, n_parts)
    data['K_rep'] = data['c_rep'] * np.random.uniform(0.08, 0.15, n_parts)
    data['c_scr'] = data['c_buy'] * np.random.uniform(0.10, 0.15, n_parts)

    data['h_S_base'] = data['c_buy'] * np.random.uniform(0.012, 0.018, n_parts)
    data['h_U_base'] = data['h_S_base'] * 1.5
    data['h_loc_mult'] = np.array([2.5, 1.0, 1.0])
    
    data['h_S'] = np.zeros((n_parts, n_locations))
    data['h_U'] = np.zeros((n_parts, n_locations))
    for i in range(n_parts):
        for l in range(n_locations):
            data['h_S'][i, l] = data['h_S_base'][i] * data['h_loc_mult'][l]
            data['h_U'][i, l] = data['h_U_base'][i] * data['h_loc_mult'][l]

    data['c_bo']  = data['c_buy'] * np.random.uniform(1.5, 2.5, n_parts)
    data['c_AOG'] = np.array([150000, 200000, 180000])

    data['c_tr'] = np.zeros((n_parts, n_arcs))
    for i in range(n_parts):
        for arc in range(n_arcs):
            data['c_tr'][i, arc] = data['c_buy'][i] * 0.02

    avg_demand_per_period = np.mean(data['demand'][:, :, :, 1])
    total_demand = avg_demand_per_period * n_parts

    data['repair_capacity'] = np.zeros((n_shops, n_periods))
    for k in range(n_shops):
        for t in range(n_periods):
            share = 0.6 if k == 0 else 0.4
            data['repair_capacity'][k, t] = total_demand * share * diff["cap_mult"]

    data['resource_usage'] = np.ones((n_parts, n_shops))

    total_high_demand = np.sum(data['demand'][:, :, :, 1])
    avg_cost = np.mean(data['c_buy'])
    base_budget = (total_high_demand / n_periods) * avg_cost * diff["budget_mult"]
    data['budget'] = np.array([base_budget * random.uniform(0.95, 1.05) for _ in range(n_periods)])

    data['init_S']  = np.zeros((n_parts, n_locations), dtype=int)
    data['init_U']  = np.zeros((n_parts, n_locations), dtype=int)
    data['init_BO'] = np.zeros((n_parts, n_locations), dtype=int)

    init_mult_S = [4.0, 0.2, 0.2]
    init_mult_U = [2.0, 0.1, 0.1]
    
    for i in range(n_parts):
        for l in range(n_locations):
            avg_high = np.mean(data['demand'][i, l, :, 1])
            data['init_S'][i, l] = max(1, int(np.ceil(avg_high * init_mult_S[l])))
            data['init_U'][i, l] = max(1, int(np.ceil(avg_high * init_mult_U[l])))

    data['Delta_buy'] = np.zeros((n_parts, n_locations), dtype=int)
    data['Delta_rep'] = np.zeros((n_parts, n_locations), dtype=int)
    for i in range(n_parts):
        for l in range(n_locations):
            avg_demand_il = np.mean(data['demand'][i, l, :, :])
            data['Delta_buy'][i, l] = max(3, int(avg_demand_il * 1.5))
            data['Delta_rep'][i, l] = max(2, int(avg_demand_il * 1.2))

    data['beta'] = np.zeros((n_parts, n_locations))
    for i, p in enumerate(parts):
        crit = part_char[p]["criticality"]
        if crit == "high":
            target = min(0.98, diff["service_level"] + 0.03)
        elif crit == "medium":
            target = diff["service_level"]
        else:
            target = max(0.85, diff["service_level"] - 0.05)
        for l in range(n_locations):
            data['beta'][i, l] = target

    data['alpha'] = diff["max_aog"]

    min_cost = float(np.min(data['c_buy']))
    max_budget = float(np.max(data['budget']))
    max_units_by_budget = int(np.ceil(max_budget / max(1.0, min_cost))) + 5
    max_demand_any = int(np.max(data['demand']))
    data['M'] = min(max_units_by_budget, max_demand_any * 3, 100)

    print("=" * 80)
    print("TWO-STAGE STOCHASTIC ROTABLE MODEL (PDF-COMPLIANT)".center(80))
    print("=" * 80)
    print(f"Difficulty={difficulty} | Seed={seed}")
    print(f"Parts={n_parts} | Periods={n_periods} | Scenarios={n_scenarios} | Locations={n_locations}")
    print(f"Critical items={critical_items} | M={data['M']}")
    print("=" * 80 + "\n")

    return data


def print_input_data(data):
    n_parts = data['n_parts']
    n_locations = data['n_locations']
    n_periods = data['n_periods']
    n_scenarios = data['n_scenarios']
    parts = data['parts']
    locations = data['locations']
    scenarios = data['scenarios']

    print("\n" + "=" * 80)
    print("INPUT DATA".center(80))
    print("=" * 80)

    print("\n[1] COST PARAMETERS (per part)")
    rows = []
    for i in range(n_parts):
        rows.append({
            "Part": parts[i],
            "c_buy": f"{data['c_buy'][i]:,.0f}",
            "K_buy": f"{data['K_buy'][i]:,.0f}",
            "c_exp": f"{data['c_exp'][i]:,.0f}",
            "c_rep": f"{data['c_rep'][i]:,.0f}",
            "K_rep": f"{data['K_rep'][i]:,.0f}",
            "c_scr": f"{data['c_scr'][i]:,.0f}",
            "c_bo": f"{data['c_bo'][i]:,.0f}",
        })
    print(pd.DataFrame(rows).to_string(index=False))

    print("\n[2] HOLDING COSTS (per part, per location)")
    for l in range(n_locations):
        rows = []
        for i in range(n_parts):
            rows.append({
                "Part": parts[i],
                "h_S": f"{data['h_S'][i, l]:,.2f}",
                "h_U": f"{data['h_U'][i, l]:,.2f}",
            })
        print(f"\nLocation: {locations[l]}")
        print(pd.DataFrame(rows).to_string(index=False))

    print("\n[3] LEAD TIMES")
    for s in range(n_scenarios):
        rows = []
        for i in range(n_parts):
            rows.append({
                "Part": parts[i],
                "L_reg": int(data['L_reg'][i, 0, s]),
                "L_exp": int(data['L_exp'][i, 0, s]),
                "L_rep": int(data['L_rep'][i, 0, s]),
            })
        print(f"\nScenario: {scenarios[s]}")
        print(pd.DataFrame(rows).to_string(index=False))

    print("\n[4] DEMAND (per part, per location, summed over periods)")
    for s in range(n_scenarios):
        print(f"\nScenario: {scenarios[s]}")
        for l in range(n_locations):
            rows = []
            for i in range(n_parts):
                total_demand = sum(data['demand'][i, l, t, s] for t in range(n_periods))
                avg_demand = total_demand / n_periods
                rows.append({
                    "Part": parts[i],
                    "Total": int(total_demand),
                    "Avg/Period": f"{avg_demand:.1f}",
                })
            print(f"  Location: {locations[l]}")
            print(pd.DataFrame(rows).to_string(index=False))

    print("\n[5] INITIAL INVENTORY")
    for l in range(n_locations):
        rows = []
        for i in range(n_parts):
            rows.append({
                "Part": parts[i],
                "init_S": int(data['init_S'][i, l]),
                "init_U": int(data['init_U'][i, l]),
                "init_BO": int(data['init_BO'][i, l]),
            })
        print(f"\nLocation: {locations[l]}")
        print(pd.DataFrame(rows).to_string(index=False))

    print("\n[6] SERVICE LEVELS (beta)")
    rows = []
    for i in range(n_parts):
        row = {"Part": parts[i]}
        for l in range(n_locations):
            row[locations[l]] = f"{data['beta'][i, l]:.2%}"
        rows.append(row)
    print(pd.DataFrame(rows).to_string(index=False))

    print("\n[7] SCRAP PROBABILITY")
    rows = []
    for i in range(n_parts):
        row = {"Part": parts[i]}
        for s in range(n_scenarios):
            row[scenarios[s]] = f"{data['p_scr'][i, s]:.2%}"
        rows.append(row)
    print(pd.DataFrame(rows).to_string(index=False))

    print("\n[8] BUDGET & CAPACITY")
    print(f"  Budget per period: {[f'${b:,.0f}' for b in data['budget']]}")
    print(f"  Repair capacity (Shop1): {[f'{c:.0f}' for c in data['repair_capacity'][0, :]]}")
    print(f"  Repair capacity (Shop2): {[f'{c:.0f}' for c in data['repair_capacity'][1, :]]}")
    print(f"  AOG cost per location: {[f'${c:,.0f}' for c in data['c_AOG']]}")
    print(f"  Max AOG probability (alpha): {data['alpha']:.2%}")

    print("\n[9] SCENARIO PROBABILITIES")
    print(f"  {data['prob']}")

    print("\n" + "=" * 80)


# MODEL CREATION

def create_hybrid_model(data):
    model = gp.Model("TwoStage_Rotable_PDF")

    I = range(data['n_parts'])
    L = range(data['n_locations'])
    T = range(data['n_periods'])
    S = range(data['n_scenarios'])
    K = range(data['n_shops'])
    E = data['transfer_arcs']
    A = range(data['n_arcs'])  
    I_crit = data['critical_items']
    M = int(data['M'])
    scen_names = data['scenarios']

    delta_buy = model.addVars(I, L, T, vtype=GRB.BINARY,  name="delta_buy")  
    delta_rep = model.addVars(I, L, T, vtype=GRB.BINARY,  name="delta_rep")  
    x_reg     = model.addVars(I, L, T, vtype=GRB.INTEGER, lb=0, name="x_reg")  
    x_exp     = model.addVars(I, L, T, vtype=GRB.INTEGER, lb=0, name="x_exp")  
    y         = model.addVars(I, L, T, vtype=GRB.INTEGER, lb=0, name="y")      
    z         = model.addVars(I, A, T, vtype=GRB.INTEGER, lb=0, name="z")      

    q     = model.addVars(I, L, T, S, vtype=GRB.INTEGER, lb=0, name="q")      
    S_inv = model.addVars(I, L, T, S, vtype=GRB.INTEGER, lb=0, name="S")      
    U_inv = model.addVars(I, L, T, S, vtype=GRB.INTEGER, lb=0, name="U")      
    BO    = model.addVars(I, L, T, S, vtype=GRB.INTEGER, lb=0, name="BO")     
    Scr   = model.addVars(I, L, T, S, vtype=GRB.CONTINUOUS, lb=0, name="Scr") 
    AOG   = model.addVars(L, T, S, vtype=GRB.BINARY,  name="AOG")             

    def lag_var_3d(var, i, l, t, L_val):
        tt = t - L_val
        return var[i, l, tt] if tt >= 0 else 0

    def lag_y(i, l, t, L_val):
        tt = t - L_val
        return y[i, l, tt] if tt >= 0 else 0

    def lag_transfer(arc_idx, i, t, L_val):
        tt = t - L_val
        return z[i, arc_idx, tt] if tt >= 0 else 0

    procurement_cost = gp.quicksum(
        data['K_buy'][i] * delta_buy[i, l, t] +
        data['c_buy'][i] * x_reg[i, l, t] +
        (data['c_buy'][i] + data['c_exp'][i]) * x_exp[i, l, t]
        for i in I for l in L for t in T
    )

    repair_cost = gp.quicksum(
        data['K_rep'][i] * delta_rep[i, l, t] +
        data['c_rep'][i] * y[i, l, t]
        for i in I for l in L for t in T
    )

    transfer_cost = gp.quicksum(
        data['c_tr'][i, arc_idx] * z[i, arc_idx, t]
        for i in I for arc_idx in A for t in T
    )

    holding_cost = gp.quicksum(
        data['prob'][scen_names[s]] * (
            data['h_S'][i, l] * S_inv[i, l, t, s] +
            data['h_U'][i, l] * U_inv[i, l, t, s]
        )
        for i in I for l in L for t in T for s in S
    )

    backorder_cost = gp.quicksum(
        data['prob'][scen_names[s]] * data['c_bo'][i] * BO[i, l, t, s]
        for i in I for l in L for t in T for s in S
    )

    scrap_cost = gp.quicksum(
        data['prob'][scen_names[s]] * data['c_scr'][i] * Scr[i, l, t, s]
        for i in I for l in L for t in T for s in S
    )

    aog_cost = gp.quicksum(
        data['prob'][scen_names[s]] * data['c_AOG'][l] * AOG[l, t, s]
        for l in L for t in T for s in S
    )

    model.setObjective(
        procurement_cost + repair_cost + transfer_cost + 
        holding_cost + backorder_cost + scrap_cost + aog_cost,
        GRB.MINIMIZE
    )

    # === CONSTRAINTS ===
    
    # K1: Demand-backorder balance
    for i in I:
        for l in L:
            for t in T:
                for s in S:
                    prev_BO = data['init_BO'][i, l] if t == 0 else BO[i, l, t - 1, s]
                    model.addConstr(
                        q[i, l, t, s] + BO[i, l, t, s] == int(data['demand'][i, l, t, s]) + prev_BO,
                        name=f"K1_{i}_{l}_{t}_{s}")

    # K2: Fulfillment upper bound
    for i in I:
        for l in L:
            for t in T:
                for s in S:
                    prev_BO = data['init_BO'][i, l] if t == 0 else BO[i, l, t - 1, s]
                    model.addConstr(
                        q[i, l, t, s] <= int(data['demand'][i, l, t, s]) + prev_BO,
                        name=f"K2_{i}_{l}_{t}_{s}")

    for i in I:
        for l in L:
            for t in T:
                for s in S:
                    L_rep_val = int(data['L_rep'][i, l, s])
                    y_lag = lag_y(i, l, t, L_rep_val)
                    model.addConstr(
                        Scr[i, l, t, s] == float(data['p_scr'][i, s]) * y_lag,
                        name=f"Scr_{i}_{l}_{t}_{s}")

    # K3: Serviceable inventory balance
    for i in I:
        for l in L:
            for t in T:
                for s in S:
                    prev_S = data['init_S'][i, l] if t == 0 else S_inv[i, l, t - 1, s]
                    
                    L_reg_val = int(data['L_reg'][i, l, s])
                    L_exp_val = int(data['L_exp'][i, l, s])
                    arr_buy = lag_var_3d(x_reg, i, l, t, L_reg_val) + lag_var_3d(x_exp, i, l, t, L_exp_val)
                    
                    L_rep_val = int(data['L_rep'][i, l, s])
                    y_lag = lag_y(i, l, t, L_rep_val)
                    arr_repair = y_lag - Scr[i, l, t, s]
                    
                    arr_transfer = gp.quicksum(
                        lag_transfer(arc_idx, i, t, int(data['L_tr'][arc_idx, s]))
                        for arc_idx, (l_from, l_to) in enumerate(E) if l_to == l
                    )
                    
                    out_transfer = gp.quicksum(
                        z[i, arc_idx, t]
                        for arc_idx, (l_from, l_to) in enumerate(E) if l_from == l
                    )
                    
                    model.addConstr(
                        S_inv[i, l, t, s] == prev_S + arr_buy + arr_repair + arr_transfer - q[i, l, t, s] - out_transfer,
                        name=f"K3_{i}_{l}_{t}_{s}")

    # K4: Unserviceable inventory balance (PDF: U = prev_U + rho*q - y)
    for i in I:
        for l in L:
            for t in T:
                for s in S:
                    prev_U = data['init_U'][i, l] if t == 0 else U_inv[i, l, t - 1, s]
                    model.addConstr(
                        U_inv[i, l, t, s] == prev_U + int(data['rho'][i]) * q[i, l, t, s] - y[i, l, t],
                        name=f"K4_{i}_{l}_{t}_{s}")

    # K5: Repair initiation limit (PDF: y <= prev_U + rho*q)
    for i in I:
        for l in L:
            for t in T:
                for s in S:
                    prev_U = data['init_U'][i, l] if t == 0 else U_inv[i, l, t - 1, s]
                    model.addConstr(
                        y[i, l, t] <= prev_U + int(data['rho'][i]) * q[i, l, t, s],
                        name=f"K5_{i}_{l}_{t}_{s}")

    # K6: Repair capacity
    for k in K:
        for t in T:
            model.addConstr(
                gp.quicksum(data['resource_usage'][i, k] * y[i, l, t] for i in I for l in L) <= data['repair_capacity'][k, t],
                name=f"K6_{k}_{t}")

    # K7: Budget constraint (PDF: here-and-now costs only)
    for t in T:
        model.addConstr(
            gp.quicksum(
                data['c_buy'][i] * x_reg[i, l, t] +
                (data['c_buy'][i] + data['c_exp'][i]) * x_exp[i, l, t] +
                data['c_rep'][i] * y[i, l, t] +
                data['K_buy'][i] * delta_buy[i, l, t] +
                data['K_rep'][i] * delta_rep[i, l, t] +
                gp.quicksum(data['c_tr'][i, arc_idx] * z[i, arc_idx, t] 
                           for arc_idx, (l_from, l_to) in enumerate(E) if l_from == l)
                for i in I for l in L) <= float(data['budget'][t]),
            name=f"K7_{t}")

    # K8: Setup activation (Big-M)
    for i in I:
        for l in L:
            for t in T:
                model.addConstr(x_reg[i, l, t] + x_exp[i, l, t] <= M * delta_buy[i, l, t], name=f"K8_buy_{i}_{l}_{t}")
                model.addConstr(y[i, l, t] <= M * delta_rep[i, l, t], name=f"K8_rep_{i}_{l}_{t}")

    # K9: AOG linking (critical items backorder -> AOG)
    for l in L:
        for t in T:
            for s in S:
                for i in I_crit:
                    model.addConstr(BO[i, l, t, s] <= M * AOG[l, t, s], name=f"K9_{i}_{l}_{t}_{s}")

    # K10: Service level (expected fill-rate)
    for i in I:
        for l in L:
            total_demand = sum(data['prob'][scen_names[s]] * int(data['demand'][i, l, t, s]) for t in T for s in S)
            if total_demand > 0:
                total_fulfill = gp.quicksum(data['prob'][scen_names[s]] * q[i, l, t, s] for t in T for s in S)
                model.addConstr(total_fulfill >= float(data['beta'][i, l]) * total_demand, name=f"K10_{i}_{l}")

    # K11: AOG probability limit
    for l in L:
        model.addConstr(
            gp.quicksum(data['prob'][scen_names[s]] * AOG[l, t, s] for t in T for s in S) <= float(data['alpha']) * len(list(T)),
            name=f"K11_{l}")

    # K12: Plan stability (here-and-now variables, location-indexed Delta as per PDF)
    for i in I:
        for l in L:
            for t in range(1, len(list(T))):
                # Purchase stability
                X_t = x_reg[i, l, t] + x_exp[i, l, t]
                X_prev = x_reg[i, l, t - 1] + x_exp[i, l, t - 1]
                model.addConstr(X_t - X_prev <= int(data['Delta_buy'][i, l]), name=f"K12_buy_up_{i}_{l}_{t}")
                model.addConstr(X_prev - X_t <= int(data['Delta_buy'][i, l]), name=f"K12_buy_dn_{i}_{l}_{t}")
                
                model.addConstr(y[i, l, t] - y[i, l, t-1] <= int(data['Delta_rep'][i, l]), name=f"K12_rep_up_{i}_{l}_{t}")
                model.addConstr(y[i, l, t-1] - y[i, l, t] <= int(data['Delta_rep'][i, l]), name=f"K12_rep_dn_{i}_{l}_{t}")

    model.update()
    return model, x_reg, x_exp, y, z, S_inv, U_inv, BO, q, AOG, Scr, delta_rep, delta_buy


# RESULTS OUTPUT

def print_key_tables(model, data, x_reg, x_exp, y, z, S_inv, U_inv, BO, q, Scr, delta_rep, delta_buy):
    I = range(data['n_parts'])
    L = range(data['n_locations'])
    T = range(data['n_periods'])
    S = range(data['n_scenarios'])
    E = data['transfer_arcs']
    A = range(data['n_arcs'])
    scen_names = data['scenarios']

    print("\n" + "=" * 100)
    print("OUTPUT TABLES".center(100))
    print("=" * 100)

    # Purchases
    print("\n[1] PURCHASES (here-and-now)")
    for l in L:
        rows = []
        for i in I:
            reg_sum = sum(int(round(x_reg[i, l, t].X)) for t in T)
            exp_sum = sum(int(round(x_exp[i, l, t].X)) for t in T)
            tot = reg_sum + exp_sum
            exp_share = (exp_sum / tot) if tot > 0 else 0.0
            rows.append({"Part": data['parts'][i], "RegBuy": reg_sum, "ExpBuy": exp_sum,
                        "TotalBuy": tot, "ExpShare": round(exp_share, 3)})
        print(f"\nLocation: {data['locations'][l]}")
        print(pd.DataFrame(rows).to_string(index=False))

    # Repairs (here-and-now, same for all scenarios)
    print("\n[2] REPAIRS (here-and-now, y[i,l,t])")
    for l in L:
        rows = []
        for i in I:
            y_total = sum(int(round(y[i, l, t].X)) for t in T)
            rows.append({"Part": data['parts'][i], "TotalY": y_total})
        print(f"\nLocation: {data['locations'][l]}")
        print(pd.DataFrame(rows).to_string(index=False))

    # Transfers (indexed by arc)
    print("\n[3] TRANSFERS (here-and-now)")
    for arc_idx, (l_from, l_to) in enumerate(E):
        rows = []
        for i in I:
            val = sum(int(round(z[i, arc_idx, t].X)) for t in T)
            rows.append({"Part": data['parts'][i], "Arc": f"{data['locations'][l_from]}→{data['locations'][l_to]}", "Total": val})
        print(f"\n{data['locations'][l_from]} → {data['locations'][l_to]}")
        print(pd.DataFrame(rows).to_string(index=False))

    # Inventory/BO/Scr (scenario-dependent recourse)
    print("\n[4] INVENTORY / BO / SCR (recourse)")
    for s in S:
        print(f"\nScenario: {scen_names[s]}")
        for l in L:
            rows = []
            for i in I:
                rows.append({
                    "Part": data['parts'][i],
                    "SumBO": int(sum(round(BO[i, l, t, s].X) for t in T)),
                    "SumSCR": round(sum(Scr[i, l, t, s].X for t in T), 2),
                    "EndS": int(round(S_inv[i, l, max(T), s].X)),
                    "EndU": int(round(U_inv[i, l, max(T), s].X)),
                })
            print(f"\nLocation: {data['locations'][l]}")
            print(pd.DataFrame(rows).to_string(index=False))

    print("\n" + "=" * 100)


def print_financial_results(data, x_reg, x_exp, y, z, S_inv, U_inv, BO, Scr, delta_rep, delta_buy, AOG):
    I = range(data['n_parts'])
    L = range(data['n_locations'])
    T = range(data['n_periods'])
    S = range(data['n_scenarios'])
    A = range(data['n_arcs'])
    scen_names = data['scenarios']

    buy_setup = sum(data['K_buy'][i] * delta_buy[i, l, t].X for i in I for l in L for t in T)
    reg_buy = sum(data['c_buy'][i] * x_reg[i, l, t].X for i in I for l in L for t in T)
    exp_buy = sum((data['c_buy'][i] + data['c_exp'][i]) * x_exp[i, l, t].X for i in I for l in L for t in T)
    procurement_total = buy_setup + reg_buy + exp_buy

    rep_setup = sum(data['K_rep'][i] * delta_rep[i, l, t].X for i in I for l in L for t in T)
    rep_process = sum(data['c_rep'][i] * y[i, l, t].X for i in I for l in L for t in T)
    repair_total = rep_setup + rep_process

    transfer_total = sum(data['c_tr'][i, arc_idx] * z[i, arc_idx, t].X for i in I for arc_idx in A for t in T)

    holding_S = sum(data['prob'][scen_names[s]] * data['h_S'][i, l] * S_inv[i, l, t, s].X 
                    for i in I for l in L for t in T for s in S)
    holding_U = sum(data['prob'][scen_names[s]] * data['h_U'][i, l] * U_inv[i, l, t, s].X 
                    for i in I for l in L for t in T for s in S)
    holding_total = holding_S + holding_U

    backorder_total = sum(data['prob'][scen_names[s]] * data['c_bo'][i] * BO[i, l, t, s].X 
                          for i in I for l in L for t in T for s in S)

    scrap_total = sum(data['prob'][scen_names[s]] * data['c_scr'][i] * Scr[i, l, t, s].X 
                      for i in I for l in L for t in T for s in S)

    aog_total = sum(data['prob'][scen_names[s]] * data['c_AOG'][l] * AOG[l, t, s].X 
                    for l in L for t in T for s in S)

    grand_total = (procurement_total + repair_total + transfer_total + holding_total + 
                   backorder_total + scrap_total + aog_total)

    print("\n" + "=" * 60)
    print("FINANCIAL RESULTS".center(60))
    print("=" * 60)
    
    rows = [
        {"Cost Category": "PROCUREMENT", "Amount ($)": "", "% of Total": ""},
        {"Cost Category": "  Buy Setup (K_buy)", "Amount ($)": f"{buy_setup:,.2f}", "% of Total": f"{100*buy_setup/grand_total:.1f}%"},
        {"Cost Category": "  Regular Buy (c_buy)", "Amount ($)": f"{reg_buy:,.2f}", "% of Total": f"{100*reg_buy/grand_total:.1f}%"},
        {"Cost Category": "  Expedited Buy", "Amount ($)": f"{exp_buy:,.2f}", "% of Total": f"{100*exp_buy/grand_total:.1f}%"},
        {"Cost Category": "  Subtotal", "Amount ($)": f"{procurement_total:,.2f}", "% of Total": f"{100*procurement_total/grand_total:.1f}%"},
        {"Cost Category": "", "Amount ($)": "", "% of Total": ""},
        {"Cost Category": "REPAIR", "Amount ($)": "", "% of Total": ""},
        {"Cost Category": "  Repair Setup (K_rep)", "Amount ($)": f"{rep_setup:,.2f}", "% of Total": f"{100*rep_setup/grand_total:.1f}%"},
        {"Cost Category": "  Repair Processing", "Amount ($)": f"{rep_process:,.2f}", "% of Total": f"{100*rep_process/grand_total:.1f}%"},
        {"Cost Category": "  Subtotal", "Amount ($)": f"{repair_total:,.2f}", "% of Total": f"{100*repair_total/grand_total:.1f}%"},
        {"Cost Category": "", "Amount ($)": "", "% of Total": ""},
        {"Cost Category": "TRANSFER", "Amount ($)": f"{transfer_total:,.2f}", "% of Total": f"{100*transfer_total/grand_total:.1f}%"},
        {"Cost Category": "", "Amount ($)": "", "% of Total": ""},
        {"Cost Category": "HOLDING (expected)", "Amount ($)": "", "% of Total": ""},
        {"Cost Category": "  Serviceable (h_S)", "Amount ($)": f"{holding_S:,.2f}", "% of Total": f"{100*holding_S/grand_total:.1f}%"},
        {"Cost Category": "  Unserviceable (h_U)", "Amount ($)": f"{holding_U:,.2f}", "% of Total": f"{100*holding_U/grand_total:.1f}%"},
        {"Cost Category": "  Subtotal", "Amount ($)": f"{holding_total:,.2f}", "% of Total": f"{100*holding_total/grand_total:.1f}%"},
        {"Cost Category": "", "Amount ($)": "", "% of Total": ""},
        {"Cost Category": "BACKORDER (expected)", "Amount ($)": f"{backorder_total:,.2f}", "% of Total": f"{100*backorder_total/grand_total:.1f}%"},
        {"Cost Category": "SCRAP (expected)", "Amount ($)": f"{scrap_total:,.2f}", "% of Total": f"{100*scrap_total/grand_total:.1f}%"},
        {"Cost Category": "AOG PENALTY (expected)", "Amount ($)": f"{aog_total:,.2f}", "% of Total": f"{100*aog_total/grand_total:.1f}%"},
        {"Cost Category": "", "Amount ($)": "", "% of Total": ""},
        {"Cost Category": "=" * 30, "Amount ($)": "=" * 15, "% of Total": "=" * 10},
        {"Cost Category": "GRAND TOTAL", "Amount ($)": f"{grand_total:,.2f}", "% of Total": "100.0%"},
    ]
    
    print(pd.DataFrame(rows).to_string(index=False))
    print("=" * 60)


# MAIN

if __name__ == "__main__":
    data = generate_data_hybrid(difficulty="medium", seed=42)
    print_input_data(data)

    print("Building model...\n")
    model, x_reg, x_exp, y, z, S_inv, U_inv, BO, q, AOG, Scr, delta_rep, delta_buy = create_hybrid_model(data)

    model.Params.TimeLimit = 180
    model.Params.MIPGap = 0.01
    model.Params.OutputFlag = 1

    print("Optimizing...\n")
    model.optimize()

    if model.Status in [GRB.OPTIMAL, GRB.TIME_LIMIT] and model.SolCount > 0:
        gap = model.MIPGap if model.SolCount > 0 else None
        print(f"\n Status={model.Status} | Obj=${model.ObjVal:,.2f} | Gap={gap*100:.2f}% | Runtime={model.Runtime:.2f}s")
        print_financial_results(data, x_reg, x_exp, y, z, S_inv, U_inv, BO, Scr, delta_rep, delta_buy, AOG)
        print_key_tables(model, data, x_reg, x_exp, y, z, S_inv, U_inv, BO, q, Scr, delta_rep, delta_buy)

    elif model.Status == GRB.INFEASIBLE:
        print("\n INFEASIBLE")
        model.computeIIS()
        model.write("iis.ilp")
        for c in model.getConstrs():
            if c.IISConstr:
                print(f"  - {c.ConstrName}")
    else:
        print(f"\n Failed. Status: {model.Status}")
