#!/bin/bash
#
# Unpacks the sentence corpus that code/global_variable.py reads (data/sentences/sentences.train,
# sentences.eval, sentences_test.txt, ...) from the data/sentences.zip shipped in the repository. Run
# from the project root. Idempotent: an unpacked corpus is kept.

set -euo pipefail

[[ -s data/sentences/sentences.train ]] || unzip -q -o data/sentences.zip -d data
