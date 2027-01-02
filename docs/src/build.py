import pathlib, sys, typst
here = pathlib.Path(__file__).parent
for f in sorted(here.glob("*.typ")):
    if f.name == "style.typ":
        continue
    out = here.parent / (f.stem + ".pdf")
    typst.compile(str(f), output=str(out))
    print(out.name)
