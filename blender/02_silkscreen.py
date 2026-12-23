"""Gerber silkscreen -> transparent PNG, cropped to the board outline.
usage: python 02_silkscreen.py F_Silkscreen.gbr Edge_Cuts.gbr assets/silk_top.png"""
import sys, re, cairosvg
from gerbonara import GerberFile
from gerbonara.utils import MM
silk, edge = GerberFile.open(sys.argv[1]), GerberFile.open(sys.argv[2])
b = edge.bounding_box(MM)
svg = str(silk.to_svg(force_bounds=b, arg_unit=MM, fg="white", bg="none"))
cairosvg.svg2png(bytestring=svg.encode(), write_to=sys.argv[3], output_width=4096)
print("board bounds mm", b)
