import pandas as pd
import numpy as np
import math
import heapq
import random
import itertools
import matplotlib.pyplot as plt

# ==========================================
# 1. Haversine Mesafe Fonksiyonu
# ==========================================
def haversine(lat1, lon1, lat2, lon2):
    R = 6371.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2.0) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2.0) ** 2
    return R * 2.0 * math.atan2(math.sqrt(a), math.sqrt(1.0 - a))

# ==========================================
# 2. A* Algoritmasi (Hedef testi acilirken, esitlikte alfabetik)
# ==========================================
def a_star(graph, coords, start, goal, use_heuristic=True, custom_h=None):
    def get_h(node):
        if not use_heuristic:
            return 0.0
        if custom_h is not None:
            return custom_h.get(node, 0.0)
        lat1, lon1 = coords[node]
        lat2, lon2 = coords[goal]
        return haversine(lat1, lon1, lat2, lon2)

    open_list = []
    heapq.heappush(open_list, (get_h(start), start, 0.0, [start]))
    closed_set = set()
    expanded_order = []

    while open_list:
        f, current, g, path = heapq.heappop(open_list)
        if current in closed_set:
            continue
        closed_set.add(current)
        expanded_order.append(current)

        # Hedef testi dugum acilirken yapilir
        if current == goal:
            return path, round(g, 4), expanded_order

        for neighbor, weight in sorted(graph.get(current, []), key=lambda x: x[0]):
            if neighbor not in closed_set:
                new_g = g + weight
                new_f = new_g + get_h(neighbor)
                heapq.heappush(open_list, (new_f, neighbor, new_g, path + [neighbor]))

    return None, float('inf'), expanded_order

# ==========================================
# 3. Genetik Algoritma (Permutasyon, Rulet, OX, Swap Mutasyon, Elitizm)
# ==========================================
def tour_length(tour, depot, dist_matrix):
    total = dist_matrix[(depot, tour[0])]
    for i in range(len(tour) - 1):
        total += dist_matrix[(tour[i], tour[i + 1])]
    total += dist_matrix[(tour[-1], depot)]
    return round(total, 4)

def ordered_crossover(p1, p2):
    size = len(p1)
    a, b = sorted(random.sample(range(size), 2))
    child = [None] * size
    child[a:b+1] = p1[a:b+1]
    p2_filtered = [gene for gene in p2 if gene not in child]
    idx = 0
    for i in range(size):
        if child[i] is None:
            child[i] = p2_filtered[idx]
            idx += 1
    return child

def swap_mutation(ind, pm):
    ind = ind[:]
    if random.random() < pm:
        i, j = random.sample(range(len(ind)), 2)
        ind[i], ind[j] = ind[j], ind[i]
    return ind

def roulette_selection(population, fitnesses):
    total_fit = sum(fitnesses)
    pick = random.uniform(0, total_fit)
    current = 0.0
    for ind, fit in zip(population, fitnesses):
        current += fit
        if current >= pick:
            return ind[:]
    return population[-1][:]

def run_ga(addresses, depot, dist_matrix, pop_size=50, generations=200, pc=0.9, pm=0.1, seed=42):
    random.seed(seed)
    population = [random.sample(addresses, len(addresses)) for _ in range(pop_size)]
    best_history = []
    avg_history = []

    best_ind = None
    best_len = float('inf')

    for gen in range(generations):
        lengths = [tour_length(ind, depot, dist_matrix) for ind in population]
        fitnesses = [1.0 / l for l in lengths]

        gen_best_idx = int(np.argmin(lengths))
        gen_best_len = lengths[gen_best_idx]
        if gen_best_len < best_len:
            best_len = gen_best_len
            best_ind = population[gen_best_idx][:]

        best_history.append(best_len)
        avg_history.append(float(np.mean(lengths)))

        # Elitizm: En iyi birey aynen sonraki nesle gecer
        elite = population[gen_best_idx][:]
        next_pop = [elite]

        while len(next_pop) < pop_size:
            p1 = roulette_selection(population, fitnesses)
            p2 = roulette_selection(population, fitnesses)
            if random.random() < pc:
                c1 = ordered_crossover(p1, p2)
                c2 = ordered_crossover(p2, p1)
            else:
                c1, c2 = p1[:], p2[:]
            c1 = swap_mutation(c1, pm)
            c2 = swap_mutation(c2, pm)
            next_pop.append(c1)
            if len(next_pop) < pop_size:
                next_pop.append(c2)

        population = next_pop

    return [depot] + best_ind + [depot], best_len, best_history, avg_history

if __name__ == "__main__":
    # ------------------------------------------
    # TEST 1: ORNEKSEHIR DOGRULAMASI
    # ------------------------------------------
    ornek_edges = [
        ("S","A",5), ("S","B",5), ("A","C",4), ("A","E",8),
        ("B","C",5), ("B","D",4), ("C","E",4), ("D","E",5),
        ("D","F",4), ("E","G",5), ("F","G",4)
    ]
    ornek_graph = {}
    for a, b, w in ornek_edges:
        ornek_graph.setdefault(a, []).append((b, w))
        ornek_graph.setdefault(b, []).append((a, w))

    ornek_h = {"S":15, "A":13, "B":11, "C":9, "D":7, "E":5, "F":3, "G":0}

    p_h, d_h, exp_h = a_star(ornek_graph, {}, "S", "G", use_heuristic=True, custom_h=ornek_h)
    p_0, d_0, exp_0 = a_star(ornek_graph, {}, "S", "G", use_heuristic=False)

    print("=== ORNEKSEHIR A* TESTI ===")
    print(f"A* (h=kus ucusu): Yol={'-'.join(p_h)}, km={d_h}, Acilma={''.join(exp_h)} ({len(exp_h)} dugum)")
    print(f"A* (h=0)        : Yol={'-'.join(p_0)}, km={d_0}, Acilma={''.join(exp_0)} ({len(exp_0)} dugum)")

    ornek_nodes = ["S", "A", "B", "F", "G"]
    ornek_dist = {}
    for u in ornek_nodes:
        for v in ornek_nodes:
            if u != v:
                _, d_uv, _ = a_star(ornek_graph, {}, u, v, use_heuristic=False)
                ornek_dist[(u, v)] = d_uv

    ornek_tour, ornek_tlen, _, _ = run_ga(["A", "B", "F", "G"], "S", ornek_dist, seed=42)
    print(f"Orneksehir GA Turu: {'-'.join(ornek_tour)} = {ornek_tlen} km\n")

    # ------------------------------------------
    # TEST 2: BEYLIKDUZU YAKUPLU MAHALLESI
    # ------------------------------------------
    df_n = pd.read_csv("noktalar.csv")
    df_y = pd.read_csv("yollar.csv")

    coords = {r["ad"]: (r["enlem"], r["boylam"]) for _, r in df_n.iterrows()}
    graph = {}
    for _, r in df_y.iterrows():
        a, b, w = r["a"], r["b"], float(r["km"])
        graph.setdefault(a, []).append((b, w))
        graph.setdefault(b, []).append((a, w))

    depot = "D1"
    addresses = [f"T{i}" for i in range(1, 9)]

    print("=== YAKUPLU A* KARSILASTIRMASI (D1 -> T1..T8) ===")
    astar_rows = []
    for addr in addresses:
        path_h, dist_h, exp_h = a_star(graph, coords, depot, addr, use_heuristic=True)
        path_0, dist_0, exp_0 = a_star(graph, coords, depot, addr, use_heuristic=False)
        astar_rows.append({
            "Hedef": addr,
            "Yol (h=Haversine)": "-".join(path_h),
            "Mesafe (km)": dist_h,
            "Acilan Dugum (h)": len(exp_h),
            "Acilan Dugum (h=0)": len(exp_0),
            "Fark": len(exp_0) - len(exp_h)
        })
    df_astar = pd.DataFrame(astar_rows)
    print(df_astar.to_string(index=False))

    # 36 nokta cifti icin A* mesafe matrisi
    all_delivery_nodes = [depot] + addresses
    dist_matrix = {}
    for u in all_delivery_nodes:
        for v in all_delivery_nodes:
            if u != v:
                _, d_uv, _ = a_star(graph, coords, u, v, use_heuristic=True)
                dist_matrix[(u, v)] = d_uv

    # Kaba kuvvet (8! = 40.320) optimum tur
    opt_len = float('inf')
    opt_tour = None
    for perm in itertools.permutations(addresses):
        l = tour_length(perm, depot, dist_matrix)
        if l < opt_len:
            opt_len = l
            opt_tour = [depot] + list(perm) + [depot]

    print(f"\n=== KABA KUVVET (8! = 40.320) OPTIMUM TUR ===")
    print(f"Optimum Tur: {'-'.join(opt_tour)} = {opt_len} km")

    # 10 Seed Deneyi (Kendi ogrenci numarani base_seed kismina yazabilirsin)
    base_seed = 2322120082
    exp_rows = []
    sample_best_hist, sample_avg_hist = None, None
    opt_hits_mut = 0
    opt_hits_nomut = 0

    for i in range(10):
        s = base_seed + i
        t_mut, l_mut, bh, ah = run_ga(addresses, depot, dist_matrix, pm=0.1, seed=s)
        t_nomut, l_nomut, _, _ = run_ga(addresses, depot, dist_matrix, pm=0.0, seed=s)
        if abs(l_mut - opt_len) < 1e-6:
            opt_hits_mut += 1
        if abs(l_nomut - opt_len) < 1e-6:
            opt_hits_nomut += 1
        if i == 0:
            sample_best_hist, sample_avg_hist = bh, ah
        exp_rows.append({
            "Seed": s,
            "pm=0.1 En Iyi (km)": l_mut,
            "pm=0.1 Tur": "-".join(t_mut),
            "pm=0.0 En Iyi (km)": l_nomut
        })

    df_exp = pd.DataFrame(exp_rows)
    print("\n=== 10 SEED GENETIK ALGORITMA DENEYI ===")
    print(df_exp.to_string(index=False))
    print(f"\npm=0.1 -> En Iyi: {df_exp['pm=0.1 En Iyi (km)'].min()} km | Ortalama: {df_exp['pm=0.1 En Iyi (km)'].mean():.4f} km | Optimuma Ulasma: {opt_hits_mut}/10")
    print(f"pm=0.0 -> En Iyi: {df_exp['pm=0.0 En Iyi (km)'].min()} km | Ortalama: {df_exp['pm=0.0 En Iyi (km)'].mean():.4f} km | Optimuma Ulasma: {opt_hits_nomut}/10")

    # Grafikler
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

    axes[0].plot(range(1, 201), sample_best_hist, label="En İyi Tur (km)", color="#1f77b4", linewidth=2.2)
    axes[0].plot(range(1, 201), sample_avg_hist, label="Popülasyon Ortalaması (km)", color="#ff7f0e", linestyle="--", linewidth=1.6)
    axes[0].axhline(opt_len, color="#2ca02c", linestyle=":", linewidth=1.5, label=f"Global Optimum ({opt_len} km)")
    axes[0].set_title("Genetik Algoritma Yakınsama Grafiği", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("Nesil")
    axes[0].set_ylabel("Tur Uzunluğu (km)")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    for _, r in df_y.iterrows():
        lat1, lon1 = coords[r["a"]]
        lat2, lon2 = coords[r["b"]]
        axes[1].plot([lon1, lon2], [lat1, lat2], color="#cccccc", linewidth=1.5, zorder=1)

    for idx in range(len(opt_tour) - 1):
        u, v = opt_tour[idx], opt_tour[idx + 1]
        path_uv, _, _ = a_star(graph, coords, u, v, use_heuristic=True)
        for k in range(len(path_uv) - 1):
            n1, n2 = path_uv[k], path_uv[k + 1]
            axes[1].plot([coords[n1][1], coords[n2][1]], [coords[n1][0], coords[n2][0]],
                         color="#d62728", linewidth=2.4, alpha=0.85, zorder=2)

    for node, (lat, lon) in coords.items():
        if node == "D1":
            color, marker, sz = "#2ca02c", "s", 110
        elif node.startswith("T"):
            color, marker, sz = "#1f77b4", "o", 80
        else:
            color, marker, sz = "#7f7f7f", "^", 60
        axes[1].scatter(lon, lat, c=color, marker=marker, s=sz, zorder=3, edgecolors="black")
        axes[1].annotate(node, (lon, lat), xytext=(4, 4), textcoords="offset points", fontsize=9, fontweight="bold")

    axes[1].set_title(f"Yakuplu Teslimat Ağı ve Optimum Tur ({opt_len} km)", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("Boylam")
    axes[1].set_ylabel("Enlem")
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("yakuplu_sonuclar.png", dpi=200)
    plt.show()
