import sys, json

def apply(path, repl):
    lines = open(path, encoding="utf-8").read().split("\n")
    # sort by line desc to avoid shifting
    for ln in sorted(repl.keys(), reverse=True):
        idx = ln - 1  # 0-based; ln is marker line number
        # find body start
        m = idx + 1
        while m < len(lines) and lines[m].startswith("    "):
            m += 1
        body_end = m  # exclusive
        new_body = repl[ln]
        new_lines = []
        for para in new_body.split("\n"):
            if para.strip() == "":
                new_lines.append("")
            else:
                new_lines.append("    " + para)
        lines[idx + 1:body_end] = new_lines
    open(path, "w", encoding="utf-8").write("\n".join(lines))

if __name__ == "__main__":
    path = sys.argv[1]
    repl = json.loads(sys.argv[2])
    apply(path, {int(k): v for k, v in repl.items()})
    print("applied", len(repl), "blocks to", path)
