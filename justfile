set windows-shell := ["cmd.exe", "/c"]

run := "uv run --no-sync"
python_test_command := "pytest"
open_file_command := if os_family() == "windows" { "start" } else { "xdg-open" }
del_command := if os_family() == "windows" { "del" } else { "gio trash" }

# List available recipes
default:
    @just --list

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
    {{ run }} python -m {{ python_test_command }}

test-fast:
    {{ run }} python -m {{ python_test_command }} -m "not slow"

cover-base:
    {{ run }} coverage run -m {{ python_test_command }}

cover-xml: cover-base
    {{ run }} coverage xml

cover-html: cover-base
    {{ run }} coverage html

cover: cover-html
    {{ open_file_command }} htmlcov/index.html > /dev/null 2>&1 &
    {{ del_command }} .coverage*

# Packaging

build:
    {{ del_command }} -f dist/*
    uv build

#upload:
#    twine upload dist/*
#
#upload-test:
#    twine upload --repository testpypi dist/*

# Video

video-render:
    {{ run }} python -m manim render videos/explanation.py --progress_bar display -p -f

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
    {{ run }} ruff check --fix
    {{ run }} black .
    {{ run }} isort .

check-ruff:
    {{ run }} ruff check

check-black:
    {{ run }} black --check .

check-isort:
    {{ run }} isort --check .

check-mypy:
    {{ run }} dmypy run -- codenames_solvers/

check-pylint:
    {{ run }} pylint codenames_solvers/ --fail-under=10

lint: format && check-pylint
    {{ run }} pre-commit run --all-files

# Quick and dirty

wip: format
    git add .
    git commit -m "Auto commit." --no-verify

amend: format
    git add .
    git commit --amend --no-edit --no-verify

RUN := "uv run"

# Install

install-all:
    uv sync --all-groups --all-extras

# Lock

check-lock:
    uv lock --check

# Lint

check-ty:
    {{ RUN }} ty check .
