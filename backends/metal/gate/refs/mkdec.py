"""mkdec.py OUT [T=512]: the decode-route D10 set `inkdec` (23 Nov): 32 sequences of T tokens, each from a different
real document, in ref_logits.py's token-file format ("B T", one line per sequence).
  sequences 0..15   code: transformers' modeling_*.py files taken from the END of the sorted list (ink8k / toks16k
                    use the first files), one file per sequence, starting 300 tokens in (past the licence header);
  sequences 16..31  prose: macOS's Perl pods (/System/Library/Perl/5.34/pods, a fixed list), one pod per sequence,
                    starting 100 tokens in.
32 sequences so that real decode steps of 9, 16 and 32 rows can be teacher-forced (ink_test tfdec), and so that the
gate's bootstrap resamples whole sequences (>= 8). Prints each sequence's source file."""
import glob, os, sys
import transformers
from transformers import AutoTokenizer
out, T = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 512
tok = AutoTokenizer.from_pretrained(os.path.expanduser("~/models/Inkling-2-Mini"))
root = os.path.dirname(transformers.__file__)
code = sorted(glob.glob(root + "/models/*/modeling_*.py"))[::-1]
PODS = ("perlfaq1 perlfaq2 perlfaq3 perlfaq4 perlfaq5 perlfaq6 perlfaq7 perlfaq8 perlfaq9 perlstyle perlsyn perlop "
        "perlre perlobj perlipc perlsec perlrun perlsub perlref perldata perlvar perlmod perlport perlunicode").split()
pods = ["/System/Library/Perl/5.34/pods/%s.pod" % p for p in PODS]
seqs, src = [], []
for files, skip, want in ((code, 300, 16), (pods, 100, 32)):
    for f in files:
        if len(seqs) == want:
            break
        if not os.path.exists(f):
            continue
        ids = tok.encode(open(f, errors="replace").read(), add_special_tokens=False)
        if len(ids) < skip + T:
            continue
        seqs.append(ids[skip:skip + T]); src.append(f)
assert len(seqs) == 32, len(seqs)
with open(out, "w") as fo:
    fo.write(f"32 {T}\n")
    for s in seqs:
        fo.write(" ".join(map(str, s)) + "\n")
for i, f in enumerate(src):
    print(i, f.replace(root, "transformers"))
