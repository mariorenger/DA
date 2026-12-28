"""One reader for every saved answer: the stored answer, or where it is missing the last boxed yes or no in the raw text (hgcd.threestage.parse_yes, amendment of Round 118)."""
from hgcd.threestage import parse_yes
def fill(x):
    """x: a saved items table with raw and pred. Arms whose answer comes from a program (read, pot) must not be passed."""
    x["pred"] = [p if isinstance(p, str) else parse_yes(str(t)) for p, t in zip(x.pred, x.raw)]; return x
