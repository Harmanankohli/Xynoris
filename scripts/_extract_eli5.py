import sys, re

ELI5_RE = re.compile(r'^\s*\?\?\?\+\s+eli5\s+"(.*)"\s*$')
HEAD_RE = re.compile(r'^(#{1,6})\s+')

def extract(path):
    lines = open(path, encoding="utf-8").read().split("\n")
    out = []
    for i, line in enumerate(lines):
        if ELI5_RE.match(line):
            ctx = []
            k = i - 1
            gap = 0
            while k >= 0 and len(ctx) < 16:
                l = lines[k]
                if HEAD_RE.match(l) or ELI5_RE.match(l):
                    break
                if l.strip() == "":
                    gap += 1
                    if gap >= 3:
                        break
                else:
                    gap = 0
                ctx.insert(0, l)
                k -= 1
            body = []
            m = i + 1
            while m < len(lines) and (lines[m].startswith("    ") or lines[m].strip() == ""):
                body.append(lines[m])
                m += 1
            out.append((i + 1, "\n".join(ctx), "\n".join(body)))
    return out

if __name__ == "__main__":
    for path in sys.argv[1:]:
        print("=" * 80)
        print("FILE:", path)
        for ln, ctx, body in extract(path):
            print("-" * 60)
            print("BLOCK at line", ln)
            print("PRECEDING:\n" + ctx)
            print("BODY:\n" + body)
