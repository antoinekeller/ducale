# Common tasks, run from the repo root.
PY ?= python3

.PHONY: help test test-sim test-jetson docs deploy-diff deploy thor-sync thor-train thor-eval thor-pull

help:
	@grep -E '^[a-z-]+:.*##' Makefile | sed 's/:.*## /\t/'

test: ## offline tests: no hardware, no GPU (some skip without torch)
	$(PY) -m unittest discover -s tests

test-sim: ## scripted mission on the PX4 SITL + Gazebo YOU started: flies the simulated drone (MAVLink only, no camera)
	DUCALE_SIM=1 $(PY) -m unittest tests.test_mission -v

test-jetson: ## camera + VLM tests on the connected Jetson: make test-jetson URL=http://192.168.55.1:8080 (moves the view, restores it)
	@test -n "$(URL)" || { echo "usage: make test-jetson URL=http://192.168.55.1:8080"; exit 2; }
	DUCALE_JETSON_URL=$(URL) $(PY) -m unittest tests.test_jetson_camera -v

docs: ## regenerate the parts of the docs that come from the code (the command table)
	$(PY) scripts/gen_docs.py

deploy-diff: ## what differs between this repo and the Jetson (changes nothing)
	scripts/deploy.sh -d

deploy: ## install changed files on the Jetson, restart the affected services (one sudo prompt)
	scripts/deploy.sh

thor-sync: ## copy the training code and the frozen test set to thor (ARGS=-n for a dry run)
	scripts/thor.sh sync $(ARGS)

thor-train: ## generate data and train on thor: make thor-train NAME=qwen05_v10
	scripts/thor.sh train $(NAME)

thor-eval: ## score a model on the frozen test set: make thor-eval NAME=qwen05_v10
	scripts/thor.sh eval $(NAME)

thor-pull: ## copy a trained model back to models/runs/ (not in git)
	scripts/thor.sh pull $(NAME)
