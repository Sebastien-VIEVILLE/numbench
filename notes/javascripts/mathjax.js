// MathJax configuration of the notes site (step 0.6), loaded before MathJax itself.
//
// pymdownx.arithmatex (mkdocs.yml) wraps each equation of the notes in an element of
// class "arithmatex", with the delimiters \( ... \) (inline) and \[ ... \] (display).
// MathJax ignores the rest of the page. In this file, a backslash in a string is
// written "\\": "\\(" is the two characters \( .
window.MathJax = {
  tex: {
    inlineMath: [["\\(", "\\)"]],
    displayMath: [["\\[", "\\]"]],
    processEscapes: true,
    processEnvironments: true
  },
  options: {
    ignoreHtmlClass: ".*|",
    processHtmlClass: "arithmatex"
  }
};

// The theme publishes each new page on document$ (instant navigation): typeset it again.
document$.subscribe(() => {
  MathJax.startup.output.clearCache();
  MathJax.typesetClear();
  MathJax.texReset();
  MathJax.typesetPromise();
});
