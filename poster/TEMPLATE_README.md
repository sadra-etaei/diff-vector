# Poster template

## Compile

From this folder, run:

```sh
latexmk main.tex
```

The included `.latexmkrc` selects **XeLaTeX** and automatically runs BibTeX
and the additional LaTeX passes needed for references. The result is `main.pdf`.
Compilation stops on errors instead of silently producing an incomplete PDF.

In a graphical editor, open `main.tex` and choose **XeLaTeX**, not pdfLaTeX.
The editor hint at the top of `main.tex` also selects XeLaTeX in supporting editors.

Without latexmk, run these commands in order:

```sh
xelatex -halt-on-error main.tex
bibtex main
xelatex -halt-on-error main.tex
xelatex -halt-on-error main.tex
```

## On a new device

- **macOS:** install MacTeX.
- **Windows:** install MiKTeX (allow missing packages to be installed), or TeX Live.
  MiKTeX's latexmk also needs Perl; install Strawberry Perl, or use the manual commands above.
- **Linux:** install TeX Live. On Debian/Ubuntu, the required collections are:
  `sudo apt install texlive-xetex texlive-latex-extra texlive-fonts-recommended texlive-pictures latexmk`.
- **Overleaf:** upload the whole project as a ZIP, set the main document to `main.tex`,
  and select **XeLaTeX** in the project compiler settings.

Copy the whole project, including `fonts/`, `logos/`, both `.sty` files and
`poster.bib`. No font installation or font download is needed during compilation.
After the TeX packages are installed, local compilation works offline.

The document uses standard TeX packages including Beamer, beamerposter,
fontspec, Latin Modern, ragged2e, changepage, booktabs, TikZ and PGFPlots.
It does not require shell escape.

## What was wrong

The original theme loaded Raleway and Lato by their system font names. The
compilation log reported `The font "Raleway" cannot be found` and the same
error for Lato, followed by many `Missing character ... in font nullfont`
messages. Nonstop compilation continued and wrote a PDF despite these errors.

The theme now loads the included regular, bold, italic and bold italic font
files directly. The legacy T1 text encoding was removed for the Unicode
compiler. Latin Modern remains for scalable mathematical fonts.
The theme's exscale override was removed because it replaced those scalable
symbols and caused font size substitution warnings at poster sizes.

The old instructions ran XeLaTeX only once and skipped BibTeX, leaving the
bibliography unbuilt. Use latexmk or all four manual commands above.

The page dimensions were also specified twice with different values. There
is now one setting in `main.tex`, preserving the final size of **42 × 32.5 inches**
(106.68 × 82.55 cm).

## Editing

Edit the title, authors and block content in `main.tex`, and bibliography entries
in `poster.bib`. Colors are in `beamercolorthemeucf.sty`; typography and block
styles are in `beamerthemegemini.sty`.

If an earlier failed compilation left stale files, run `latexmk -C main.tex`
and then `latexmk main.tex`. The clean command also removes `main.pdf`.

Font provenance and license texts are included in `fonts/README.md` and the
respective font folders.
