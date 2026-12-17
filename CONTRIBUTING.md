# Contributing

This repository holds the code, data pipeline and report for a course research project: it asks
when training a model to lower a readability formula (FKGL) stops making text easier for people
to read. Bug reports, reproduction attempts, questions and fixes are all welcome.

## Set up

You need [uv](https://docs.astral.sh/uv/). From the repository root:

```bash
uv sync
```

## Before you open a pull request

Run the Python checks that CI runs (ruff, mypy, pylint and pyscn):

```bash
uv run poe check
```

CI also checks the shell scripts with shellcheck and shfmt, which `poe check` does not run:

```bash
uv run shellcheck scripts/*.sh scripts/cluster/*.sh
```

```bash
uv run shfmt -d -i 4 -ci -sr scripts/*.sh scripts/cluster/*.sh
```

Run the tests:

```bash
uv run poe test
```

`uv run poe` lists the other shortcuts, such as `fmt` to format the code and `report` to build
the PDF.

- Write commit messages in the [Conventional Commits](https://www.conventionalcommits.org/) form,
  such as `fix(eval): skip empty rewrites` or `docs: explain the judge endpoint`.
- For a large change, open an issue first so we can agree on the approach.
- Signed commits are not required.

## Where things live

- The docs site sources are in `docs/`; the report is in `report/` (LaTeX, ACL template).
- The training and evaluation scripts in `scripts/cluster/` need the GPU cluster the project
  used. [docs/cluster.md](docs/cluster.md) explains each script and what it needs.
- Security problems go through [SECURITY.md](SECURITY.md), not public issues.

By taking part you agree to follow the [Code of Conduct](CODE_OF_CONDUCT.md).
