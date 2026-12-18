# The replication pipeline. `make all` runs every stage, figure and table; `make help` lists the targets.
PYTHON ?= python
OUT := $(if $(BC_OUT),$(BC_OUT),out)
STAGES := $(sort $(wildcard scripts/[1-9]*.py))
FIGURES := $(sort $(wildcard figures/fig*.py))
TABLES := $(sort $(wildcard tables/tab*.py))

.PHONY: help fetch stages figures tables all test clean

help:
	@echo "make fetch     mirror the dataset into data/hub (about 4 GB, ten to twenty minutes)"
	@echo "make stages    recompute every number under out/"
	@echo "make figures   draw every figure into out/figures"
	@echo "make tables    write every table into out/tables"
	@echo "make all       stages, figures and tables (about four minutes)"
	@echo "make test      compare the outputs with the paper's values, after make all"
	@echo "make clean     delete out/"
	@echo ""
	@echo "PYTHON=...     the interpreter to use (default: python)"
	@echo "BC_HUB=...     where the mirror lives (default: data/hub)"
	@echo "BC_OUT=...     where the outputs go (default: out)"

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
	@test -f $(OUT)/measures.csv || { echo "$(OUT)/measures.csv is missing: run 'make all' first"; exit 1; }
	$(PYTHON) -m pytest -q -rs

clean:
	rm -rf $(OUT)
