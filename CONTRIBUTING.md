# Contributing

Thanks for taking the time to contribute!

From opening a bug report to creating a pull request: every contribution is
appreciated and welcome. If you're planning to implement a new feature or change
the api, please create an [issue first](https://github.com/deel-ai/puncc/issues/new). This way we can ensure that your precious work is not overlapping with other WIP.


## Setup with make

- Clone the repo `git clone https://github.com/deel-ai/puncc`.
- Go to your freshly downloaded repo `cd puncc`
- Create a virtual environment and install the necessary dependencies for development:

  `make prepare-dev && source puncc-dev-env/bin/activate`.

Welcome to the team !


## Documentation

From the repository root in an activated Python 3.11+ environment:

```bash
python -m pip install -e ".[docs,numpy,sklearn]"
make doc        # strict Sphinx build; open docs/build/html/index.html
make doc-check  # also run doctests and notebook checks
```

Edit the sources in `docs/`. Use MyST Markdown for guides, `testcode` and
`testoutput` for runnable examples, and reStructuredText for the API and
theory. Use Sphinx roles for classes, methods and labeled equations. Add
scientific references to `docs/source/refs.bib` and cite their BibTeX keys.

Add each notebook once to `docs/tutorials.md`. Save relevant results, clear
error outputs and use ordinary Python cells. MyST-NB renders saved outputs.
`docs/check_notebooks.py` checks notebook structure and PUNCC imports, then
runs the `OFFLINE` examples in separate NumPy kernels without rewriting files.
Run other tutorials separately with the documented dependencies and datasets.

Pull requests produce a downloadable `documentation` artifact. Manual workflow
runs also check external inventories and links. To repeat that network step:

```bash
PUNCC_INTERSPHINX=1 KERAS_BACKEND=numpy python -m sphinx -b linkcheck -n -W --keep-going docs docs/build/linkcheck
```

Successful pushes to `main` publish the checked artifact to `gh-pages/docs`.

## Tests

Run `make test` for NumPy or `make test BACKEND=torch` for a specific installed
backend. `make test-all` runs the backend environments through tox.

Please, make sure you run all the tests at least once before opening a pull request.

A word about [Pylint](https://pypi.org/project/pylint/):
> Pylint is a Python static code analysis tool which looks for programming errors, helps enforcing a coding standard, sniffs for code smells and offers simple refactoring suggestions.

Basically, it will check that your code follows a certain number of convention. Any Pull Request will go through a Github workflow ensuring that your code respect the Pylint conventions (most of them at least).

## Submitting Changes

After getting some feedback, push to your fork and submit a pull request. We
may suggest some changes, improvements or alternatives, but for small changes
your pull request should be accepted quickly (see [Governance policy](GOVERNANCE.md)).

Something that will increase the chance that your pull request is accepted:

- Write tests and ensure that the existing ones pass.
- If `make test` is succesful, you have fair chances to pass the CI workflows (linting and test)
- Follow the existing coding style and run `make check_all` to check all files format.
- Write a [good commit message](https://tbaggery.com/2008/04/19/a-note-about-git-commit-messages.html) (we follow a lowercase convention).
- For a major fix/feature make sure your PR has an issue and if it doesn't, please create one. This would help discussion with the community, and polishing ideas in case of a new feature.
