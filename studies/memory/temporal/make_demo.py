from pathlib import Path

def read(f):
    return Path(f).read_text(encoding="utf-8")

page = read("demo.html.in").replace("__PACK__", read("embedded.json")).replace("__FORWARD__", read("forward.js"))
Path("temporal.html").write_text(page, encoding="utf-8")
