#!/bin/sh
# Bundles the learning viewer into src/sign_bridge/instructor/page/viewer.min.js (needs esbuild and three in NODE_PATH).
cd "$(dirname "$0")/../../.." || exit 1
NODE_PATH=${NODE_PATH:-.build/js/node_modules} node .build/js/node_modules/esbuild/bin/esbuild tools/instructor/viewer/src/main.js \
  --bundle --minify --legal-comments=inline --charset=utf8 --outfile=src/sign_bridge/instructor/page/viewer.min.js --log-level=warning
