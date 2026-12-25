#!/bin/sh
# Bundles the landing page's 3D hands into src/sign_bridge/ui/landing.min.js (needs esbuild and three in NODE_PATH).
cd "$(dirname "$0")/../.." || exit 1
NODE_PATH=${NODE_PATH:-.build/js/node_modules} node .build/js/node_modules/esbuild/bin/esbuild tools/landing/src/main.js \
  --bundle --minify --format=esm --target=es2022 --legal-comments=inline --charset=utf8 --outfile=src/sign_bridge/ui/landing.min.js --log-level=warning
