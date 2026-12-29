"""Gate 3d: causal graphs drawn in software engineering papers, read by hand from the rendered figures. Writes data/se_dags.json and checks them.
Usage: python3 tools/gate3d.py"""
import itertools, json, networkx as nx
G = [  # group, paper, figure and page, X, Y, unobserved, arrows
 ("Torkar, Furia, Feldt, Frattini", "arXiv 2301.07524", "Fig. 5b, p. 14", "language", "rank", ["skill"],
  "language>size language>rank nickname>language nickname>skill challenge>nickname challenge>skill challenge>rank skill>size skill>rank"),
 ("Torkar, Furia, Feldt, Frattini", "arXiv 2501.17026", "Fig. 6, p. 12", "T", "E", [],
  "S>T S>E K>S K>E D>E B>S B>E B>H B>P H>E H>P P>E O>P O>L O>E O>T L>E T>E"),
 ("Soares, da Costa, Kulesza", "arXiv 2309.10205", "Fig. 11, p. 25", "CI", "BugReport", [],
  "Age>CI Age>BugReport CI>Overconfidence Overconfidence>BugReport CI>BugReport CI>Communication Communication>BugReport CI>MergeConflicts CI>CommitFrequency CI>TestsVolume TestsVolume>CommitFrequency TestsVolume>BugReport CommitFrequency>MergeConflicts IssueType>CommitFrequency IssueType>Communication"),
 ("Borg and others, Ericsson", "arXiv 2209.08955", "Fig. 10, p. 44", "Routing", "TotalTime", ["Quality", "Difficulty", "Delays"],
  "Customer>Quality Uncertainty>Routing Routing>Response Routing>Correct Correct>PingPong Quality>Uncertainty Quality>Correct Quality>PingPong Quality>Analysis Difficulty>Uncertainty Difficulty>Correct Difficulty>PingPong Difficulty>Analysis Difficulty>Implementation Priority>Response Priority>Analysis Priority>Implementation Priority>Delays PingPong>Analysis Analysis>Implementation Response>TotalTime PingPong>TotalTime Analysis>TotalTime Implementation>TotalTime Delays>TotalTime"),
 ("Adejumo, Vaccargiu, Johnson", "arXiv 2612.34971", "Fig. 1, p. 3", "ReadyLate", "FoundAfterRelease", [],
  "Composition>ReadyLate Composition>ProblemsInCode ReadyLate>ProblemsInCode ReadyLate>SoakTime ProblemsInCode>FoundAfterRelease SoakTime>FoundAfterRelease"),
 ("Issa Mattos, Liu", "arXiv 2204.08743", "Fig. 1, p. 3", "ClimateSW", "Energy", ["BasePreference", "ClimatePerformance"],
  "City>Variant City>Energy City>BasePreference Variant>ClimateSW Variant>Energy Random>ClimateSW ClimateSW>Energy ClimateSW>ClimatePerformance BasePreference>ClimatePerformance BasePreference>TempSetting ClimatePerformance>TempSetting TempSetting>Energy"),
 ("Schulte, Fraser, Herbold", "arXiv 2602.03585", "Fig. 2, p. 4", "Coverage", "Bug", ["Developer", "Reviewers"],
  "Developer>Reviewers Developer>Complexity Developer>Thoroughness Developer>Bug Reviewers>Thoroughness Reviewers>Bug Complexity>Reviewers Complexity>Thoroughness Complexity>Coverage Complexity>Bug Thoroughness>Bug Thoroughness>TopicCoverage TopicCoverage>Coverage ChangeType>Complexity ChangeType>Coverage ChangeType>Bug CIErrors>Coverage CIErrors>Bug TypeScript>Coverage TypeScript>Bug TopicImpl>Bug PrevChanges>Bug Coverage>Bug"),
 ("Clark, Foster, Hierons, Walkinshaw", "arXiv 2209.00357", "Fig. 7, p. 25", "beta", "I", [],
  "L>A L>beta L>CH A>S A>CS A>CW S>I CS>I CW>I beta>I CH>I"),
 ("Leidekker, Oprescu, Bergmans", "UvA-DARE paper8", "Fig. 2, p. 5", "CloneChange", "Correction", ["Instances"],
  "Test>CloneChange Test>Correction Instances>CloneChange Instances>Correction CloneChange>Correction"),
 ("Kirbas, Sarro, Williams", "arXiv 2603.29929", "Fig. 1, p. 2", "TimeLost", "Happiness", [],
  "Focus>TimeLost Environment>TimeLost Understanding>TimeLost TimeLost>Happiness MeaningfulWork>Happiness"),
]
def valid(g, x, y, z):
    if set(z) & nx.descendants(g, x): return False
    h = g.copy(); h.remove_edges_from(list(g.out_edges(x)))
    return nx.is_d_separator(h, {x}, {y}, set(z))
out, ok = [], set()
for grp, src, fig, x, y, un, ar in G:
    e = [a.split(">") for a in ar.split()]; g = nx.DiGraph(e)
    obs = sorted(set(g) - {x, y} - set(un))
    mins = next((s for k in range(len(obs) + 1) if (s := [list(c) for c in itertools.combinations(obs, k) if valid(g, x, y, c)])), [])
    allv = valid(g, x, y, obs)
    q = nx.is_directed_acyclic_graph(g) and 4 <= len(g) <= 15 and bool(mins) and mins[0] != [] and not allv
    if q: ok.add(grp)
    out.append(dict(group=grp, source=src, figure=fig, x=x, y=y, unobserved=un, edges=e, smallest_valid=mins, adjust_all_valid=allv, qualifies=q))
    print("yes" if q else "no ", src, fig, len(g), "variables; smallest valid", mins, "; adjust all valid:", allv)
json.dump(out, open("data/se_dags.json", "w"), indent=1, ensure_ascii=False)
print("groups that qualify:", len(ok))
