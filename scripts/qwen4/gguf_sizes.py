import sys, collections
sys.path.insert(0, "/data/gemma4-12b/llama.cpp/gguf-py")
from gguf import GGUFReader  # header only is needed; file may be partial
import gguf, struct
f = open(sys.argv[1], "rb")
def rd(fmt):
    return struct.unpack(fmt, f.read(struct.calcsize(fmt)))[0]
def rs():
    return f.read(rd("<Q")).decode("utf-8", "replace")
SZ = {0:1,1:1,2:2,3:2,4:4,5:4,6:4,7:1,10:8,11:8,12:8}
def val(t):
    if t == 8: return rs()
    if t == 9:
        et, n = rd("<I"), rd("<Q")
        for _ in range(n): val(et)
        return None
    return f.read(SZ[t])
assert f.read(4) == b"GGUF"
rd("<I"); nt, nk = rd("<Q"), rd("<Q")
for _ in range(nk):
    rs(); val(rd("<I"))
params = collections.Counter(); byt = collections.Counter()
for _ in range(nt):
    name = rs(); nd = rd("<I"); n = 1
    for _ in range(nd): n *= rd("<Q")
    t = gguf.GGMLQuantizationType(rd("<I")); rd("<Q")
    block, bsize = gguf.GGML_QUANT_SIZES[t]
    g = ("ngram_table" if "per_layer_token_embd" in name else "model", t.name)
    params[g] += n; byt[g] += n // block * bsize
for g in params:
    print(g, f"{params[g]/1e9:.2f}B params", f"{byt[g]/1e9:.2f} GB")
print("total", f"{sum(params.values())/1e9:.2f}B", f"{sum(byt.values())/1e9:.2f} GB")
