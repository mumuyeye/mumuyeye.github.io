#!/bin/bash
set -eu
cd "$(dirname "$0")"
export PATH="/opt/homebrew/opt/ruby@3.3/bin:$PATH"
bundle config set --local path vendor/bundle
bundle check || bundle install
exec bundle exec jekyll serve --host 127.0.0.1 "$@"
