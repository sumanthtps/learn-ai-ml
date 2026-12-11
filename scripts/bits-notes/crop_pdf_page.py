import sys

import pymupdf

pdf, page, x0, y0, x1, y1, out = sys.argv[1:8]
doc = pymupdf.open(pdf)
p = doc[int(page) - 1]
rect = pymupdf.Rect(float(x0), float(y0), float(x1), float(y1))
p.get_pixmap(matrix=pymupdf.Matrix(2.2, 2.2), clip=rect).save(out)
print("page size", p.rect, "saved", out)
