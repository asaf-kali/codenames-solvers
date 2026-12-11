set windows-shell := ["cmd.exe", "/c"]

run := "uv run --no-sync"
python_test_command := "pytest"
open_file_command := if os_family() == "windows" { "start" } else { "xdg-open" }
del_command := if os_family() == "windows" { "del" } else { "gio trash" }

# List available recipes
default:
    @just --list

# Install

install: lock-check install-dev lint cover

install-dev:
    uv sync --all-extras
    uv run pre-commit install

install-lint:
    uv sync --frozen --no-install-project --only-group lint

install-test:
    uv sync --frozen --all-extras --no-default-groups --group test

install-video:
    sudo apt-get update
    sudo apt-get install ffmpeg pkg-config libcairo2-dev libpango1.0-dev --fix-missing
    uv sync --frozen --no-default-groups --group video

# Lock

lock:
    uv lock

lock-check:
    uv lock --check

# Test

cover: cover-html
    {{ open_file_command }} htmlcov/index.html > /dev/null 2>&1 &
    {{ del_command }} .coverage*

cover-base:
    {{ run }} coverage run -m {{ python_test_command }}

cover-html: cover-base
    {{ run }} coverage html

cover-xml: cover-base
    {{ run }} coverage xml

test:
    {{ run }} python -m {{ python_test_command }}

test-fast:
    {{ run }} python -m {{ python_test_command }} -m "not slow"

# Lint

check-format:
    {{ run }} ruff format --check .

check-mypy:
    {{ run }} dmypy run -- codenames_solvers/

check-pylint:
    {{ run }} pylint codenames_solvers/ --fail-under=10

check-ruff:
    {{ run }} ruff check .

check-ty:
    {{ run }} ty check .

format:
    {{ run }} ruff check --fix .
    {{ run }} ruff format .

lint: format && check-pylint
    {{ run }} pre-commit run --all-files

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

video-render:
    {{ run }} python -m manim render videos/explanation.py --progress_bar display -p -f

# Quick and dirty

amend: format
    git add .
    git commit --amend --no-edit --no-verify

wip: format
    git add .
    git commit -m "Auto commit." --no-verify
