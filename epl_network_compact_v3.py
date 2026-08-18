#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ENPSCyT 2024 — EPL-style network analysis of public attitudes toward science.

Expected structure:
    encuesta/
      Base de datos ENC_ENPSCYT 2024.csv
      Diccionario Base de datos ENC_ENPSCYT 2024.xlsx

Run:
    python epl_network.py --root encuesta
    python epl_network.py --root encuesta --tau 0.20 --nulls 250

Recommended:
    pip install pandas numpy scipy networkx scikit-learn matplotlib openpyxl igraph leidenalg

Outputs:
    encuesta/results_epl/tables/
    encuesta/results_epl/figures/
    encuesta/results_epl/summary.txt
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import re
from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import adjusted_mutual_info_score

try:
    import igraph as ig
    import leidenalg as la
    HAVE_LEIDEN = True
except ImportError:
    HAVE_LEIDEN = False

LOG = logging.getLogger("ENPSCyT")

SEED = 20260817
TAU_MIN, TAU_MAX, TAU_STEP = 0.10, 0.40, 0.025
MIN_PAIR_N, MIN_PAIR_NEFF = 500, 300.0

MISSING = {"", "nan", "none", "no sabe", "no contesta",
           "no sabe / no contesta", "ns/nc", "ns", "nc"}

MAPS = {
    "P11": {"Nada atractiva":1, "Poco atractiva":2,
            "Bastante atractiva":3, "Muy atractiva":4},
    "P12": {"Nada gratificante en lo personal":1,
            "Poco gratificante en lo personal":2,
            "Bastante gratificante en lo personal":3,
            "Muy gratificante en lo personal":4},
    "P13": {"Muy mal remunerada":1, "Mal remunerada":2,
            "Bien remunerada":3, "Muy bien remunerada":4},
    "P14": {"Nada prestigiosa":1, "Poco prestigiosa":2,
            "Bastante prestigiosa":3, "Muy prestigiosa":4},
    "P18": {"Muy insuficiente":1, "Insuficiente":2,
            "Razonablemente suficiente":3, "Muy suficiente":4},
    "P19": {"Muy en desacuerdo":1, "En desacuerdo":2,
            "De Acuerdo":3, "Muy de acuerdo":4},
    "P20": {"Tendría que disminuir":1, "Tendría que permanecer igual":2,
            "Tendría que aumentar":3},
    "P22": {"Atrasado":1, "En un lugar intermedio":2, "Adelantado":3},
    "P25": {"Nada destacado":1, "Poco destacado":2,
            "Bastante destacado":3, "Muy destacado":4},
    "P35": {"Nada":1, "Poco":2, "Algo":3, "Bastante":4, "Mucho":5},
    "P36": {"Muy negativos":1, "Negativos":2,
            "Positivos":3, "Muy positivos":4},
}

# P26_1 and P26_9 have the same wording in the official questionnaire.
# Keep P26_9 (used in the official expectations index), drop P26_1.
VARS = (
    ["P11","P12","P13","P14","P18","P19","P20","P22","P25","P29","P35","P36"]
    + [f"P26_{i}" for i in range(2,10)]
    + [f"P30_{i}" for i in range(1,10)]
    + [f"P37_{i}" for i in range(1,17)]
)


def block(v: str) -> str:
    if v in {"P11","P12","P13","P14"}:
        return "Scientist image"
    if v in {"P18","P19","P20","P22","P25"}:
        return "Science system & investment"
    if v == "P29" or v.startswith(("P26_","P30_")):
        return "General S&T attitudes"
    return "AI attitudes"


def find_one(root: Path, pattern: str) -> Path:
    """Busca recursivamente un único archivo dentro de ``root``.

    Esto permite mantener la estructura original descomprimida, por ejemplo:
    ``Base de datos (csv)/...csv`` y ``Diccionario BD/...xlsx``.
    """
    hits = sorted(
        p for p in root.rglob(pattern)
        if p.is_file() and not p.name.startswith("~$")
    )
    if not hits:
        raise FileNotFoundError(
            f"No encuentro {pattern!r} dentro de {root.resolve()} ni en sus subcarpetas"
        )
    if len(hits) > 1:
        LOG.warning(
            "Hay varios archivos que coinciden con %s; usaré %s",
            pattern, hits[0]
        )
    return hits[0]


def load(root: Path):
    csv = find_one(root, "*ENPSCYT*2024*.csv")
    xlsx = find_one(root, "*Diccionario*ENPSCYT*2024*.xlsx")
    df = pd.read_csv(csv, encoding="utf-8-sig", low_memory=False)
    dic = pd.read_excel(xlsx)
    need = set(VARS) | {"Fexp"}
    missing = sorted(need - set(df.columns))
    if missing:
        raise ValueError(f"Faltan columnas: {missing}")
    desc = dict(zip(dic["VARIABLE"].astype(str), dic["DESCRIPCIÓN"].astype(str)))
    return df, desc, csv, xlsx


def missing_text(x) -> bool:
    return pd.isna(x) or str(x).strip().lower() in MISSING


def scale10(x) -> float:
    if missing_text(x):
        return np.nan
    m = re.match(r"^(10|[1-9])(?:\s|$)", str(x).strip())
    return float(m.group(1)) if m else np.nan


def p29(x) -> float:
    if missing_text(x):
        return np.nan
    s = str(x).lower()
    if "solo traen daños" in s: return 1.0
    if "daños de la ciencia" in s and "mayores" in s: return 2.0
    if "beneficios y los daños" in s: return 3.0
    if "beneficios de la ciencia" in s and "mayores" in s: return 4.0
    if "solo traen beneficios" in s: return 5.0
    return np.nan


def recode(s: pd.Series, v: str) -> pd.Series:
    if v.startswith(("P26_","P30_","P37_")):
        return s.map(scale10).astype(float)
    if v == "P29":
        return s.map(p29).astype(float)
    mp = MAPS[v]
    return s.map(lambda x: np.nan if missing_text(x)
                 else float(mp.get(str(x).strip(), np.nan))).astype(float)


def prepare(df: pd.DataFrame):
    X = pd.DataFrame({v: recode(df[v], v) for v in VARS}, index=df.index)
    w = pd.to_numeric(df["Fexp"], errors="coerce").to_numpy(dtype=float, copy=True)
    w[~np.isfinite(w) | (w <= 0)] = np.nan
    return X, w


def kish_n(w):
    w = w[np.isfinite(w) & (w > 0)]
    return (w.sum()**2 / np.square(w).sum()) if len(w) else np.nan


def wpearson(x, y, w):
    sw = w.sum()
    mx, my = np.sum(w*x)/sw, np.sum(w*y)/sw
    dx, dy = x-mx, y-my
    den = math.sqrt(np.sum(w*dx*dx) * np.sum(w*dy*dy))
    return np.sum(w*dx*dy)/den if den > 0 else np.nan


def wspearman(x, y, w):
    ok = np.isfinite(x) & np.isfinite(y) & np.isfinite(w) & (w > 0)
    n = int(ok.sum())
    if n < MIN_PAIR_N:
        return np.nan, n, np.nan
    ww = w[ok]
    neff = kish_n(ww)
    if neff < MIN_PAIR_NEFF:
        return np.nan, n, neff
    rx = rankdata(x[ok], method="average")
    ry = rankdata(y[ok], method="average")
    return float(wpearson(rx, ry, ww)), n, float(neff)


def corr_matrix(X, w):
    cols = list(X.columns)
    R = pd.DataFrame(np.eye(len(cols)), index=cols, columns=cols)
    N = pd.DataFrame(np.nan, index=cols, columns=cols)
    E = pd.DataFrame(np.nan, index=cols, columns=cols)
    for i, a in enumerate(cols):
        for j in range(i+1, len(cols)):
            b = cols[j]
            r, n, ne = wspearman(X[a].to_numpy(float), X[b].to_numpy(float), w)
            R.loc[a,b] = R.loc[b,a] = r
            N.loc[a,b] = N.loc[b,a] = n
            E.loc[a,b] = E.loc[b,a] = ne
    return R, N, E


def graph_from_corr(R, tau, desc):
    G = nx.Graph()
    for v in R.index:
        G.add_node(v, description=desc.get(v,v), block=block(v))
    cols = list(R.index)
    for i,u in enumerate(cols):
        for j in range(i+1, len(cols)):
            v, r = cols[j], R.iat[i,j]
            if np.isfinite(r) and abs(r) >= tau:
                G.add_edge(u,v, rho=float(r), weight=float(abs(r)),
                           distance=float(1/max(abs(r),1e-12)))
    return G


def communities(G, seed=SEED):
    nodes = list(G.nodes())
    if HAVE_LEIDEN:
        idx = {n:i for i,n in enumerate(nodes)}
        edges = [(idx[u],idx[v]) for u,v in G.edges()]
        gg = ig.Graph(n=len(nodes), edges=edges, directed=False)
        gg.es["weight"] = [G[u][v]["weight"] for u,v in G.edges()]
        part = la.find_partition(gg, la.ModularityVertexPartition,
                                 weights="weight", n_iterations=-1, seed=seed)
        raw = {n:int(part.membership[i]) for i,n in enumerate(nodes)}
        q = float(part.modularity)
        method = "Leiden"
    else:
        parts = nx.community.louvain_communities(G, weight="weight", seed=seed)
        raw = {n:c for c,grp in enumerate(parts) for n in grp}
        q = nx.community.modularity(G, parts, weight="weight")
        method = "Louvain fallback"
    counts = pd.Series(list(raw.values())).value_counts()
    ren = {old:new for new,old in enumerate(counts.index,1)}
    return {n:ren[c] for n,c in raw.items()}, float(q), method


def node_metrics(G, comm, desc):
    strength = dict(G.degree(weight="weight"))
    degree = dict(G.degree())
    between = nx.betweenness_centrality(G, weight="distance", normalized=True)

    participation = {}
    within = {}
    for n in G:
        s = strength[n]
        byc = {}
        own = 0.0
        for nb in G.neighbors(n):
            x = G[n][nb]["weight"]
            byc[comm[nb]] = byc.get(comm[nb],0) + x
            if comm[nb] == comm[n]: own += x
        participation[n] = 0 if s == 0 else 1-sum((x/s)**2 for x in byc.values())
        within[n] = own

    wz = {}
    for c in sorted(set(comm.values())):
        ns = [n for n in G if comm[n] == c]
        vals = np.array([within[n] for n in ns], float)
        mu, sd = vals.mean(), vals.std()
        for n in ns: wz[n] = 0.0 if sd == 0 else (within[n]-mu)/sd

    rows=[]
    for n in G:
        rows.append(dict(variable=n, description=desc.get(n,n), block=block(n),
                         community=comm[n], degree=degree[n], strength=strength[n],
                         betweenness=between[n], participation=participation[n],
                         within_module_z=wz[n]))
    out=pd.DataFrame(rows)
    for c in ["strength","betweenness","participation"]:
        out[c+"_percentile"]=out[c].rank(pct=True)
    return out.sort_values(["community","strength"], ascending=[True,False])


def spectral(G):
    nodes=list(G.nodes())
    A=nx.to_numpy_array(G,nodelist=nodes,weight="weight")
    d=A.sum(1)
    inv=np.zeros_like(d); inv[d>0]=1/np.sqrt(d[d>0])
    L=np.eye(len(nodes))-(inv[:,None]*A*inv[None,:])
    vals,vecs=np.linalg.eigh(L)
    k=np.where(vals>1e-10)[0][:2]
    return pd.DataFrame({"x":vecs[:,k[0]],"y":vecs[:,k[1]]},index=nodes)


def robustness(R, desc, primary_comm):
    nodes=list(R.index); ref=[primary_comm[n] for n in nodes]; rows=[]
    taus=np.arange(TAU_MIN,TAU_MAX+TAU_STEP/2,TAU_STEP)
    for i,tau in enumerate(taus):
        G=graph_from_corr(R,float(tau),desc)
        c,q,_=communities(G,SEED+i)
        labels=[c[n] for n in nodes]
        comps=list(nx.connected_components(G))
        rows.append(dict(
            tau=round(float(tau),3), edges=G.number_of_edges(),
            density=nx.density(G), components=nx.number_connected_components(G),
            isolates=nx.number_of_isolates(G),
            largest_component=max(map(len,comps))/len(nodes),
            communities=len(set(c.values())), modularity_Q=q,
            AMI_vs_primary=adjusted_mutual_info_score(ref,labels)))
    return pd.DataFrame(rows)


def null_modularity(G, n_null, seed):
    rng=np.random.default_rng(seed); rows=[]
    weights=np.array([d["weight"] for *_,d in G.edges(data=True)])
    for b in range(n_null):
        H=nx.Graph(); H.add_nodes_from(G.nodes()); H.add_edges_from(G.edges())
        m=H.number_of_edges()
        try:
            nx.double_edge_swap(H, nswap=max(m,5*m), max_tries=max(100,100*m),
                                seed=int(rng.integers(2**31-1)))
        except nx.NetworkXAlgorithmError:
            LOG.warning("Null %d: edge swap incomplete; continuing.", b+1)
        wp=rng.permutation(weights)
        for (u,v),x in zip(H.edges(),wp):
            H[u][v]["weight"]=float(x); H[u][v]["distance"]=1/max(float(x),1e-12)
        _,q,_=communities(H,seed+10000+b)
        rows.append((b+1,q))
        if (b+1)%25==0: LOG.info("Null models %d/%d",b+1,n_null)
    return pd.DataFrame(rows,columns=["iteration","modularity_Q_null"])


def save(fig, path, dpi=350):
    fig.savefig(path.with_suffix(".png"),dpi=dpi,bbox_inches="tight")
    fig.savefig(path.with_suffix(".pdf"),bbox_inches="tight")
    plt.close(fig)


def make_figures(R,G,comm,M,coords,rob,nulls,figdir,tau):
    order=M.sort_values(["community","strength"],ascending=[True,False]).variable.tolist()
    fig,ax=plt.subplots(figsize=(9,8))
    im=ax.imshow(R.loc[order,order],vmin=-1,vmax=1,cmap="coolwarm")
    ax.set_xticks(range(len(order))); ax.set_yticks(range(len(order)))
    ax.set_xticklabels(order,rotation=90,fontsize=6); ax.set_yticklabels(order,fontsize=6)
    fig.colorbar(im,ax=ax,label="weighted Spearman rho")
    ax.set_title("Correlation structure ordered by Leiden community")
    fig.tight_layout(); save(fig,figdir/"fig1_correlation_matrix")

    pos=nx.spring_layout(G,seed=SEED,weight="weight",iterations=500)
    mm=M.set_index("variable")
    s=np.array([mm.loc[n,"strength"] for n in G.nodes()])
    sizes=180+900*(s-s.min())/(np.ptp(s) if np.ptp(s)>0 else 1)
    fig,ax=plt.subplots(figsize=(10,8))
    nx.draw_networkx_edges(G,pos,width=[0.5+3*G[u][v]["weight"] for u,v in G.edges()],
                           alpha=.25,ax=ax)
    nx.draw_networkx_nodes(G,pos,node_size=sizes,
        node_color=[comm[n] for n in G],cmap="tab10",edgecolors="black",linewidths=.5,ax=ax)
    labels=set(M.nlargest(8,"strength").variable)|{"P20"}
    nx.draw_networkx_labels(G,pos,labels={n:n for n in labels},font_size=8,ax=ax)
    ax.set_title(f"Attitude network |rho| >= {tau:.2f}"); ax.axis("off")
    fig.tight_layout(); save(fig,figdir/"fig2_network")

    fig,ax=plt.subplots(figsize=(8,7))
    ax.scatter(coords.x,coords.y,s=70,c=[comm[n] for n in coords.index],
               cmap="tab10",edgecolors="black",linewidths=.4)
    for n in labels:
        if n in coords.index:
            ax.annotate(n,(coords.loc[n,"x"],coords.loc[n,"y"]),
                        xytext=(4,4),textcoords="offset points",fontsize=8)
    ax.set(xlabel="Spectral coordinate 1",ylabel="Spectral coordinate 2",
           title="Normalized-Laplacian spectral embedding")
    fig.tight_layout(); save(fig,figdir/"fig3_spectral_embedding")

    mu=nulls.modularity_Q_null.mean(); sd=nulls.modularity_Q_null.std(ddof=1)
    fig,ax=plt.subplots(figsize=(8,5))
    ax.plot(rob.tau,rob.modularity_Q,marker="o",label="Observed")
    ax.axvline(tau,ls="--",label="Primary tau")
    ax.axhline(mu,ls=":",label="Null mean")
    ax.fill_between(rob.tau,mu-1.96*sd,mu+1.96*sd,alpha=.15)
    ax.set(xlabel="Threshold tau",ylabel="Modularity Q",
           title="Modularity robustness")
    ax.legend(frameon=False); fig.tight_layout()
    save(fig,figdir/"fig4_modularity_robustness")

    fig,ax=plt.subplots(figsize=(8,5))
    ax.plot(rob.tau,rob.AMI_vs_primary,marker="o")
    ax.axvline(tau,ls="--")
    ax.set(xlabel="Threshold tau",ylabel="Adjusted mutual information",
           ylim=(-.05,1.05),title="Community stability")
    fig.tight_layout(); save(fig,figdir/"fig5_community_stability")


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--root",type=Path,default=Path("."))
    ap.add_argument("--tau",type=float,default=.20)
    ap.add_argument("--nulls",type=int,default=250)
    args=ap.parse_args()

    logging.basicConfig(level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s")
    root=args.root.resolve()
    out=root/"results_epl"; tab=out/"tables"; fig=out/"figures"
    tab.mkdir(parents=True,exist_ok=True); fig.mkdir(parents=True,exist_ok=True)

    df,desc,csv,xlsx=load(root)
    LOG.info("CSV: %s", csv)
    LOG.info("Diccionario: %s", xlsx)
    X,w=prepare(df)
    LOG.info("Data: %d respondents; %d attitude items",len(df),X.shape[1])

    qa=pd.DataFrame({
        "variable":VARS,"description":[desc.get(v,v) for v in VARS],
        "block":[block(v) for v in VARS],
        "n_valid":[X[v].notna().sum() for v in VARS],
        "missing_rate":[X[v].isna().mean() for v in VARS]})
    qa.to_csv(tab/"item_QA.csv",index=False)

    R,N,NE=corr_matrix(X,w)
    R.to_csv(tab/"weighted_spearman.csv")
    N.to_csv(tab/"pairwise_n.csv"); NE.to_csv(tab/"pairwise_kish_neff.csv")

    G=graph_from_corr(R,args.tau,desc)
    comm,Q,method=communities(G)
    M=node_metrics(G,comm,desc)
    M.to_csv(tab/"node_metrics.csv",index=False)

    apriori=pd.Categorical([block(n) for n in R.index]).codes
    empirical=[comm[n] for n in R.index]
    ami_blocks=adjusted_mutual_info_score(apriori,empirical)

    coords=spectral(G)
    coords.join(M.set_index("variable")[["community","strength","block"]]).to_csv(
        tab/"spectral_coordinates.csv")

    p20=[]
    for nb in G.neighbors("P20"):
        p20.append((nb,desc.get(nb,nb),G["P20"][nb]["rho"],comm[nb]))
    pd.DataFrame(p20,columns=["neighbor","description","rho","community"])\
      .sort_values("rho",key=np.abs,ascending=False).to_csv(tab/"P20_neighbors.csv",index=False)

    rob=robustness(R,desc,comm); rob.to_csv(tab/"threshold_robustness.csv",index=False)
    nulls=null_modularity(G,args.nulls,SEED)
    nulls.to_csv(tab/"null_modularity.csv",index=False)

    make_figures(R,G,comm,M,coords,rob,nulls,fig,args.tau)

    mu=nulls.modularity_Q_null.mean(); sd=nulls.modularity_Q_null.std(ddof=1)
    z=(Q-mu)/sd
    p=(1+(nulls.modularity_Q_null>=Q).sum())/(len(nulls)+1)
    p20row=M.set_index("variable").loc["P20"]

    summary=f"""ENPSCyT 2024 — EPL network analysis
Respondents: {len(df)}
Items: {len(VARS)}
Community method: {method}
Primary tau: {args.tau:.3f}
Edges: {G.number_of_edges()}
Density: {nx.density(G):.4f}
Components: {nx.number_connected_components(G)}
Communities: {len(set(comm.values()))}
Observed modularity Q: {Q:.4f}
Null Q mean ± SD: {mu:.4f} ± {sd:.4f}
Modularity z: {z:.3f}
Empirical null p: {p:.5f}
AMI(Leiden/Louvain, a-priori questionnaire blocks): {ami_blocks:.4f}

P20:
  community={int(p20row.community)}
  degree={int(p20row.degree)}
  strength={p20row.strength:.4f}
  strength percentile={100*p20row.strength_percentile:.1f}
  betweenness={p20row.betweenness:.4f}
  participation={p20row.participation:.4f}
"""
    (out/"summary.txt").write_text(summary,encoding="utf-8")
    (out/"metadata.json").write_text(json.dumps({
        "csv":csv.name,"dictionary":xlsx.name,"seed":SEED,
        "tau":args.tau,"nulls":args.nulls,"community_method":method,
        "excluded_duplicate_item":"P26_1","retained_repeat":"P26_9",
        "survey_weight":"Fexp"},indent=2,ensure_ascii=False),encoding="utf-8")

    print(summary)
    LOG.info("Done -> %s",out)


if __name__=="__main__":
    main()
