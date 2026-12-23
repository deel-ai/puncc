"""Check every tutorial's PUNCC imports and run offline examples in fresh kernels."""

import ast
from importlib import import_module
from pathlib import Path

import nbformat
from nbclient import NotebookClient

DOCS = Path(__file__).resolve().parent
OFFLINE = (
    "puncc_intro_sklearn",
    "puncc_architecture",
    "puncc_mondrian",
    "puncc_crc",
    "puncc_adaptive_methods",
    "puncc_conformal_object_detection",
)


def check_cells(path, notebook):
    nbformat.validate(notebook)
    for index, cell in enumerate(notebook.cells, 1):
        if cell.cell_type != "code":
            continue
        location = f"{path.name}, cell {index}"
        if any(out.output_type == "error" for out in cell.outputs):
            raise ValueError(f"{location}: saved error output")
        for node in ast.walk(ast.parse(cell.source, filename=location)):
            if isinstance(node, ast.ImportFrom) and (node.module or "").startswith(
                "deel.puncc"
            ):
                module = import_module(node.module)
                for alias in node.names:
                    # A package may expose a submodule only when it is imported.
                    if not hasattr(module, alias.name):
                        try:
                            import_module(f"{node.module}.{alias.name}")
                        except ImportError as error:
                            raise ImportError(f"{location}: {error}") from error
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.startswith("deel.puncc"):
                        import_module(alias.name)


if __name__ == "__main__":
    notebooks = {}
    for path in sorted(DOCS.glob("*.ipynb")):
        print(f"Checking {path.name}", flush=True)
        notebooks[path.stem] = nbformat.read(path, as_version=4)
        check_cells(path, notebooks[path.stem])

    for name in OFFLINE:
        print(f"Executing {name}", flush=True)
        NotebookClient(notebooks[name], kernel_name="python3", timeout=120).execute(
            cwd=str(DOCS)
        )
