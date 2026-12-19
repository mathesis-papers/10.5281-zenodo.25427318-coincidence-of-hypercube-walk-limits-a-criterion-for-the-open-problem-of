Coincidence of hypercube walk limits
Haobo Ma and Wenlin Zhang
Revision 2, 19 December 2026. CC BY 4.0.

Build the paper with Tectonic 0.17.0 using
    tectonic note.tex
Alternatively, run pdflatex note.tex twice. The bibliography is inline.

With Python 3.9 or later and NumPy, run
    python3 check.py
For nine shell laws in dimension three, the script compares the Walsh
coefficients in equation (1) with matrix projections at weights 0 to 3
for both walks. It checks the bounds in Theorems 2 and 4 using rational
arithmetic. The limiting statements are proved in the paper.
