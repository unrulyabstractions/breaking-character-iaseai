# The replication pipeline. `make all` runs every stage, figure and table; `make help` lists the targets.
PYTHON ?= python
STAGES := $(sort $(wildcard scripts/[1-9]*.py))
FIGURES := $(sort $(wildcard figures/fig*.py))
TABLES := $(sort $(wildcard tables/tab*.py))

.PHONY: help fetch stages figures tables all test clean

help:
	@echo "make fetch     mirror the dataset into data/hub (about 8 GB)"
	@echo "make stages    recompute every number under out/"
	@echo "make figures   draw every figure into out/figures"
	@echo "make tables    write every table into out/tables"
	@echo "make all       stages, figures and tables"
	@echo "make test      compare the outputs with the paper's values"

fetch:
	$(PYTHON) scripts/00_fetch_data.py

stages:
	@set -e; for script in $(STAGES); do echo "== $$script"; $(PYTHON) $$script; done

figures:
	@set -e; for script in $(FIGURES); do echo "== $$script"; $(PYTHON) $$script; done

tables:
	@set -e; for script in $(TABLES); do echo "== $$script"; $(PYTHON) $$script; done

all: stages figures tables

test:
	$(PYTHON) -m pytest -q

clean:
	rm -rf out
