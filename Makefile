PYTHON_TEST_COMMAND=pytest
RUN=uv run --no-sync
ifeq ($(OS),Windows_NT)
	OPEN_FILE_COMMAND=start
	DEL_COMMAND=del
else
	OPEN_FILE_COMMAND=xdg-open
	DEL_COMMAND=gio trash
endif
.PHONY: build

# Install

install-test:
	uv sync --frozen --all-extras --no-default-groups --group test

install-lint:
	uv sync --frozen --no-install-project --only-group lint

install-dev:
	uv sync --all-extras
	uv run pre-commit install

install-video:
	sudo apt-get update
	sudo apt-get install ffmpeg pkg-config libcairo2-dev libpango1.0-dev --fix-missing
	uv sync --frozen --no-default-groups --group video

install: lock-check install-dev lint cover

# uv

lock:
	uv lock

lock-check:
	uv lock --check

# Test

test:
	$(RUN) python -m $(PYTHON_TEST_COMMAND)

test-fast:
	$(RUN) python -m $(PYTHON_TEST_COMMAND) -m "not slow"

cover-base:
	$(RUN) coverage run -m $(PYTHON_TEST_COMMAND)

cover-xml: cover-base
	$(RUN) coverage xml

cover-html: cover-base
	$(RUN) coverage html

cover: cover-html
	$(OPEN_FILE_COMMAND) htmlcov/index.html > /dev/null 2>&1 &
	$(DEL_COMMAND) .coverage*

# Packaging

build:
	$(DEL_COMMAND) -f dist/*
	uv build

#upload:
#	twine upload dist/*
#
#upload-test:
#	twine upload --repository testpypi dist/*

# Video

video-render:
	$(RUN) python -m manim render videos/explanation.py --progress_bar display -p -f

gource:
	gource \
	--seconds-per-day 0.1 \
	-2560x1440 \
	--stop-at-end \
    --highlight-users \
    --hide mouse,filenames \
    --date-format "%b %d, %Y" \
    --file-idle-time 0 \
    --background-colour 000000 \
    --output-framerate 30 \
    --output-ppm-stream - \
	| ffmpeg -y -r 30 -f image2pipe -vcodec ppm -i - -b 65536K gource.mp4

gource-all:
	bash ./videos/gource-all.sh \
	../codenames \
	../codenames-parser \
	./ \
	../generic-iterative-stemmer \
	../the-spymaster-automation \
	../the-spymaster-backend \
	../the-spymaster-bot \
	../the-spymaster-infra \
	../the-spymaster-parser \
	../the-spymaster-solvers \
	../the-spymaster-util \
	../resources

# Lint

format:
	$(RUN) ruff check --fix
	$(RUN) black .
	$(RUN) isort .

check-ruff:
	$(RUN) ruff check

check-black:
	$(RUN) black --check .

check-isort:
	$(RUN) isort --check .

check-mypy:
	$(RUN) mypy codenames_solvers/

check-pylint:
	$(RUN) pylint codenames_solvers/ --fail-under=10

lint: format
	$(RUN) pre-commit run --all-files
	@make check-pylint --no-print-directory

# Quick and dirty

wip: format
	git add .
	git commit -m "Auto commit." --no-verify

amend: format
	git add .
	git commit --amend --no-edit --no-verify
