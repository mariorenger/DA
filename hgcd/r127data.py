"""Puts the two training files of Round 127 together in a notebook and checks them against the registered sha256. The questions on the effect of X come from r127_chosen.json.xz, the rest is made again from its seeds.
usage: python3 -m hgcd.r127data r127_chosen.json.xz OUT_DIR      with --pack: python3 -m hgcd.r127data --pack FILES_DIR r127_chosen.json.xz"""
import gzip, hashlib, json, lzma, sys, time
SHA = dict(branch="ab6612fc87de43e89809df0a0ec01aa22797ff648045fb5eef16b51f0679bd6c", length="be4c0c29a206ebfc5c2e92c5d763e6a643c7607528163851bcfac131ba273073")
def common():
    from . import alltrace as A
    ev = {p[k]["prompt"] for v in A.EVAL.values() for p in A.twins(*v) for k in "ab"}
    R = [dict(prompt=x["prompt"], trace=x["local"], label=x["label"]) for x in [x for x in A.build(1500, 11) if x["qtype"] not in ("ate", "ett")] + A.methods(200, 100)] + [dict(prompt=x["prompt"], trace=x["open"], label=x["label"], open=True) for x in A.build(400, 12, (7, 8, 9))]
    return [x for x in R if x["prompt"] not in ev]
def text(I): return "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in I).encode()
def pack(d, out):
    J = {n: [json.loads(l) for l in gzip.open(f"{d}/r127_train_{n}.jsonl.gz", "rt")] for n in SHA}; k = len(common()); J = {n: v[:-k] for n, v in J.items()}; print({n: len(v) for n, v in J.items()}, "common", k); open(out, "wb").write(lzma.compress(json.dumps(J, ensure_ascii=False).encode(), preset=9 | lzma.PRESET_EXTREME))
def unpack(f, out):
    t = time.time(); J, R = json.loads(lzma.decompress(open(f, "rb").read()) if f.endswith(".xz") else open(f, encoding="utf-8").read()), common()
    for n, v in J.items():
        b = text(v + R); h = hashlib.sha256(b).hexdigest(); assert h == SHA[n], (n, h); open(f"{out}/r127_train_{n}.jsonl.gz", "wb").write(gzip.compress(b, 6, mtime=0)); print(n, len(v) + len(R), "questions, as registered", round(time.time() - t), "s", flush=True)
if __name__ == "__main__": pack(*sys.argv[2:]) if sys.argv[1] == "--pack" else unpack(*sys.argv[1:])
