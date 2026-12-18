import warnings; warnings.filterwarnings("ignore")
import itertools, random, math, pickle, os, sys
import networkx as nx, numpy as np

def cpdag_from_dag(edges, nodes):
    """Return (directed set, undirected set of frozensets): v-structures + Meek rules 1-3."""
    G = nx.DiGraph(); G.add_nodes_from(nodes); G.add_edges_from(edges)
    adj = lambda a,b: G.has_edge(a,b) or G.has_edge(b,a)
    directed=set()
    for c in G.nodes:
        ps=list(G.predecessors(c))
        for a,b in itertools.combinations(ps,2):
            if not adj(a,b): directed.add((a,c)); directed.add((b,c))
    und={frozenset(e) for e in G.edges} - {frozenset(e) for e in directed}
    return meek(directed, und, nodes)

def meek(directed, und, nodes):
    directed=set(directed); und=set(und)
    def adj(a,b): return (a,b) in directed or (b,a) in directed or frozenset((a,b)) in und
    ch=True
    while ch:
        ch=False
        for e in list(und):
            a,b=tuple(e)
            for (x,y) in ((a,b),(b,a)):   # try orient x->y
                if frozenset((x,y)) not in und: continue
                # rule1: w->x, w not adj y
                r1=any((w,x) in directed and not adj(w,y) for w in nodes if w not in (x,y))
                # rule2: x->w->y
                r2=any((x,w) in directed and (w,y) in directed for w in nodes if w not in (x,y))
                # rule3: x-w1->y, x-w2->y, w1,w2 nonadj, x-y
                ws=[w for w in nodes if w not in (x,y) and frozenset((x,w)) in und and (w,y) in directed]
                r3=any(not adj(w1,w2) for w1,w2 in itertools.combinations(ws,2))
                if r1 or r2 or r3:
                    directed.add((x,y)); und.discard(frozenset((x,y))); ch=True; break
    return directed, und

def amos(U_edges, cap=3000, rng=None):
    """enumerate AMOs of a connected chordal undirected graph given as list of frozensets; returns list of frozenset of (a,b) directed."""
    U=nx.Graph(); U.add_edges_from([tuple(e) for e in U_edges])
    if not nx.is_chordal(U): return None
    def rec(edges):
        if not edges: return [frozenset()]
        H=nx.Graph(); H.add_edges_from([tuple(e) for e in edges])
        res=[]
        for v in H.nodes:
            d=set(); und=set(edges)
            for w in H[v]: d.add((v,w)); und.discard(frozenset((v,w)))
            d,und=meek_local(d,und)
            comps=[]
            R=nx.Graph(); R.add_edges_from([tuple(e) for e in und])
            subs=[]
            for cc in nx.connected_components(R):
                subs.append(rec([e for e in und if e<=cc]))
            for combo in itertools.product(*subs):
                res.append(frozenset(d).union(*combo) if combo else frozenset(d))
                if len(res)>cap: return res
            if len(res)>cap: return res
        return res
    return rec(list(U_edges))

def meek_local(d,und):
    d=set(d); und=set(und)
    ch=True
    while ch:
        ch=False
        for e in list(und):
            a,b=tuple(e)
            for (x,y) in ((a,b),(b,a)):
                # rule 1 within component: w->x, w not adj y (adjacency among und+d)
                for (w,xx) in list(d):
                    if xx==x and w!=y:
                        if not ((w,y) in d or (y,w) in d or frozenset((w,y)) in und):
                            d.add((x,y)); und.discard(e); ch=True; break
                if ch: break
            if ch: break
    return d,und
