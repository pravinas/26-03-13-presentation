#!/usr/bin/bash

pandoc -t slidy -s slides.md -o slides.html -V slidy-url=slidy -V math='' --mathjax -V header-includes="<script id='MathJax-script' async src='https://cdn.jsdelivr.net/npm/mathjax@4/tex-mml-chtml.js'></script>
<script>MathJax={loader:{load:['ui/lazy']}}</script>"

