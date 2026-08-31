"""One-off script to build the reproduction documentation PDF (max 4 pages).
Not part of the tensor_viz package/runtime; run manually when the doc needs
regenerating: python presentation/build_pdf.py
"""
import os

import matplotlib
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    Image,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_PDF = os.path.join(HERE, "Tensor_Viz_Reproduction_Guide.pdf")

# Register a full-Unicode font (base14 Helvetica/Courier cannot render Turkish
# dotless-i/g-breve or the Greek sigma used below) using the DejaVu Sans
# family bundled with matplotlib.
_FONT_DIR = os.path.join(matplotlib.get_data_path(), "fonts", "ttf")
pdfmetrics.registerFont(TTFont("DejaVuSans", os.path.join(_FONT_DIR, "DejaVuSans.ttf")))
pdfmetrics.registerFont(TTFont("DejaVuSans-Bold", os.path.join(_FONT_DIR, "DejaVuSans-Bold.ttf")))
pdfmetrics.registerFont(TTFont("DejaVuSans-Oblique", os.path.join(_FONT_DIR, "DejaVuSans-Oblique.ttf")))
pdfmetrics.registerFont(TTFont("DejaVuSansMono", os.path.join(_FONT_DIR, "DejaVuSansMono.ttf")))
pdfmetrics.registerFontFamily(
    "DejaVuSans", normal="DejaVuSans", bold="DejaVuSans-Bold",
    italic="DejaVuSans-Oblique", boldItalic="DejaVuSans-Bold",
)

styles = getSampleStyleSheet()
for _name in ("Normal", "Title", "Heading1", "Heading2", "Heading3", "Code"):
    styles[_name].fontName = "DejaVuSans"
styles["Title"].fontName = "DejaVuSans-Bold"
styles["Heading1"].fontName = "DejaVuSans-Bold"
styles["Heading2"].fontName = "DejaVuSans-Bold"
styles["Code"].fontName = "DejaVuSansMono"

styles.add(ParagraphStyle(name="H1", parent=styles["Heading1"], fontSize=14, spaceBefore=10, spaceAfter=4))
styles.add(ParagraphStyle(name="H2", parent=styles["Heading2"], fontSize=11, spaceBefore=6, spaceAfter=2, textColor=colors.HexColor("#1530cc")))
styles.add(ParagraphStyle(name="Body", parent=styles["Normal"], fontSize=9, spaceAfter=4, leading=12))
styles.add(ParagraphStyle(name="CodeBlock", parent=styles["Code"], fontName="DejaVuSansMono", backColor=colors.HexColor("#f5f5f5"), borderPadding=4, spaceAfter=5, fontSize=8, leading=10))
styles.add(ParagraphStyle(name="Caption", parent=styles["Normal"], fontSize=7.5, textColor=colors.grey, alignment=1, spaceAfter=6))

MARGIN = 1.4 * cm
PAGE_WIDTH = A4[0] - 2 * MARGIN


def scaled_image(filename, width):
    from PIL import Image as PILImage
    path = os.path.join(HERE, filename)
    w, h = PILImage.open(path).size
    scale = width / w
    return Image(path, width=w * scale, height=h * scale)


def code(text):
    return Paragraph(text.replace("\n", "<br/>"), styles["CodeBlock"])


story = []

# ---- Title ----
story.append(Paragraph("Generic Tensor Field Visualization: Reproduction Guide", styles["Title"]))
story.append(Paragraph(
    "Visualization Lab (MW2382), TUM &nbsp;|&nbsp; Batuhan Yalnızcağil &nbsp;|&nbsp; "
    "<font color='#1530cc'>github.com/batuhanyalnizcagil/tensor-viz</font>",
    ParagraphStyle(name="Sub", parent=styles["Normal"], fontSize=9, alignment=1, textColor=colors.grey, spaceAfter=8),
))
story.append(Paragraph(
    "This guide walks through installing and running the <b>tensor_viz</b> tool and reproducing every result "
    "shown below. All the figures come from the same code that powers the interactive app, using the "
    "cantilever beam as the running example. The tool itself isn't tied to beams or to stress, though: any "
    "6-component (Voigt) or 9-component (full 3&times;3) point or cell tensor field, on any of the 5 "
    "supported 4C datasets, can be picked from the app's Dataset and Tensor field dropdowns (Section 3.6).",
    styles["Body"],
))

# ---- Data ----
story.append(Paragraph("1. Data", styles["H1"]))
story.append(Paragraph(
    "The running example is a nonlinear (EAS) FE simulation of a cantilever beam with 11 timesteps "
    "(<font face='Courier'>structure-00000..00010.pvtu</font>). Each node carries a 6-component Cauchy "
    "stress tensor (<font face='Courier'>nodal_cauchy_stresses_xyz</font>, Voigt order XX,YY,ZZ,XY,YZ,XZ) "
    "and a <font face='Courier'>displacement</font> vector. Note that the point coordinates are identical "
    "across all timesteps: it's the undeformed reference configuration, and the deformed shape only appears "
    "once the mesh is warped by the displacement field (Section 3.2). Beyond the beam, the app ships with 4 "
    "more 4C datasets: lithium metal, a simple battery cell, an artery, and a heart, all selectable at "
    "runtime (Section 3.6).",
    styles["Body"],
))

# ---- Install & Run ----
story.append(Paragraph("2. Installation &amp; Running", styles["H1"]))
story.append(code(
    "python -m venv .venv &amp;&amp; .venv\\Scripts\\activate   (Windows)\n"
    "pip install -e .\n"
    "python -m tensor_viz.main      # or: tensor-viz"
))
story.append(Paragraph(
    "Open the URL printed in the terminal (default <font face='Courier'>http://localhost:8080</font>). "
    "The side panel holds every control referenced below: Dataset, Tensor field, Display mode, Timestep, "
    "Warp scale, Seed/Glyph density, Geometry visibility and opacity, the 2D slice generator, and mp4 export.",
    styles["Body"],
))

# ---- Reproducing results ----
story.append(Paragraph("3. Reproducing each visualization", styles["H1"]))

story.append(Paragraph("3.1 Principal directions (any tensor field)", styles["H2"]))
story.append(Paragraph(
    "For each node, the selected field's 6 Voigt components (or, for a 9-component field, the full 3×3 "
    "symmetrized) are assembled into a tensor and eigen-decomposed with "
    "<font face='Courier'>numpy.linalg.eigh</font>. The eigenvector with the largest eigenvalue is drawn in "
    "<b>red</b> (max principal), the one with the smallest in <b>blue</b> (min principal). For a stress "
    "field that's tension versus compression; for strain, or any other tensor field, the same machinery "
    "applies without any changes. Eigenvectors are sign-flipped beforehand so their orientation stays "
    "consistent while tracing.",
    styles["Body"],
))

story.append(Paragraph("3.2 Warp by displacement", styles["H2"]))
story.append(Paragraph(
    "<b>Warp scale</b>: 0 = reference mesh, 1 = true deflection, &gt;1 = exaggerated "
    "(<font face='Courier'>mesh.warp_by_vector('displacement', factor=...)</font>).",
    styles["Body"],
))
story.append(scaled_image("warp_comparison.png", PAGE_WIDTH * 0.85))
story.append(Paragraph("Fig. 1: Timestep 10, warp scale 0 on the left versus 1 on the right.", styles["Caption"]))

story.append(Paragraph("3.3 Streamlines &amp; tensor glyphs", styles["H2"]))
story.append(Paragraph(
    "Choosing <b>Streamlines</b> as the Display mode seeds a line through the geometry's mid-span or "
    "mid-depth, positioned at the mesh's own center rather than the global origin so it still works on "
    "off-center geometry like the artery or the heart. <b>Seed density</b> controls how many seeds that "
    "line gets, and tube radius scales with the local eigenvalue magnitude. <b>Glyphs</b> instead draws a "
    "double-sided line at each node along both principal directions, scaled by eigenvalue magnitude, with "
    "<b>Glyph density</b> controlling how many are shown. <b>Both</b> simply overlays the two. The "
    "<b>Geometry</b> switch and its opacity field control the underlying mesh's visibility.",
    styles["Body"],
))
img_row = Table(
    [[scaled_image("3d_streamlines.png", PAGE_WIDTH * 0.48), scaled_image("3d_glyphs.png", PAGE_WIDTH * 0.48)]],
    colWidths=[PAGE_WIDTH * 0.5, PAGE_WIDTH * 0.5],
)
img_row.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"), ("LEFTPADDING", (0, 0), (-1, -1), 0), ("RIGHTPADDING", (0, 0), (-1, -1), 0)]))
story.append(img_row)
story.append(Paragraph("Fig. 2: Streamlines on the left, glyphs on the right, timestep 10, warp scale 1.", styles["Caption"]))

story.append(Paragraph("3.4 2D slice trajectory diagram (arbitrary plane)", styles["H2"]))
story.append(Paragraph(
    "In the <b>2D Slice</b> tab, set the slice plane's <b>Origin</b> (x,y,z) and <b>Normal</b> (x,y,z) in "
    "the side panel and click <b>Generate 2D slice diagram</b>. This isn't fixed to X=0 anymore: the mesh "
    "gets cut with whatever plane you give it, the selected tensor field is projected onto that plane's own "
    "local 2D basis, and the resulting 2×2 tensor is eigen-decomposed and traced with a custom 4th-order "
    "Runge-Kutta integrator over a seed grid spanning the slice's own extent. It's the classic "
    "principal-trajectory diagram, just generalized to any cut through any geometry. The figure below still "
    "uses the beam's original X=0 plane.",
    styles["Body"],
))
story.append(scaled_image("2d_slice.png", PAGE_WIDTH * 0.9))
story.append(Paragraph("Fig. 3: 2D trajectories on the X=0 slice, timestep 10, warp scale 1.", styles["Caption"]))

story.append(Paragraph("3.5 Time-series export", styles["H2"]))
story.append(Paragraph(
    "Clicking <b>Export all timesteps (mp4)</b> renders every timestep of the currently selected dataset "
    "with the current settings to <font face='Courier'>outputs/principal_stress_animation.mp4</font> "
    "(4 fps, h264).",
    styles["Body"],
))

story.append(Paragraph("3.6 Multi-dataset support &amp; loading feedback", styles["H2"]))
story.append(Paragraph(
    "The <b>Dataset</b> dropdown switches between 5 4C results: cantilever beam, lithium metal, simple "
    "battery, artery, and heart. Whenever it changes, the <b>Tensor field</b> dropdown is re-populated with "
    "whichever 6- or 9-component point or cell fields that particular dataset actually has, and the 2D "
    "slice's default origin re-centers on the new geometry automatically. All the geometric constants "
    "involved (tube and glyph size, RK4 step, seed spacing) scale with the mesh's own bounding-box size "
    "instead of being fixed numbers, so the same defaults still look reasonable whether the mesh spans "
    "millimeters or meters. The heart mesh, at around 674k points, can take anywhere from under a minute to "
    "several minutes to process, so a loading overlay and disabled controls keep that visible rather than "
    "letting the UI look like it's frozen.",
    styles["Body"],
))

story.append(Paragraph("3.7 A second dataset, to prove it rather than just describe it", styles["H2"]))
story.append(Paragraph(
    "Section 1 said the pipeline generalizes to other datasets and fields, and Section 3.4 said the 2D "
    "slice plane no longer has to sit at X=0. Both of those are easy to state and easy to get wrong in "
    "practice, so here they are shown on the artery dataset instead of the beam: the field is "
    "<font face='Courier'>nodal_GL_strains_xyz</font> (strain, not stress), and the slice plane passes "
    "through the artery's own center with a tilted normal of (0.3, 0.3, 1.0), not an axis at all. Both "
    "figures come from the exact same code path used for the beam above, just pointed at a different "
    "dataset and different settings.",
    styles["Body"],
))
story.append(scaled_image("artery_streamlines.png", PAGE_WIDTH * 0.55))
story.append(Paragraph("Fig. 4: Artery streamlines, timestep 0, GL strain field.", styles["Caption"]))
story.append(scaled_image("artery_slice.png", PAGE_WIDTH * 0.55))
story.append(Paragraph(
    "Fig. 5: 2D trajectories on a tilted slice through the artery, normal (0.3, 0.3, 1.0), not X=0.",
    styles["Caption"],
))

# ---- Legend + structure ----
story.append(Paragraph("6. Legend &amp; project structure", styles["H1"]))
story.append(Paragraph(
    "The 3D view's bottom-left overlay shows the selected field's name along with the live min and max of "
    "the max and min principal values for the current timestep, and it notes that tube and glyph thickness "
    "is proportional to the local |eigenvalue|. This custom overlay replaces PyVista's built-in legend "
    "widget, which clipped text and didn't scale well with the panel.",
    styles["Body"],
))
data = [
    ["Path", "Purpose"],
    ["tensor_viz/data_io.py", "Dataset registry, mesh loading, timestep listing, warp-by-displacement, tensor field discovery"],
    ["tensor_viz/tensor_analysis.py", "Generic 6-/9-comp tensor reconstruction, eigen-decomposition, arbitrary-plane 2D slice math"],
    ["tensor_viz/visualization.py", "Streamline tubes and tensor glyphs (PyVista/VTK), scaled to each mesh's own extent"],
    ["tensor_viz/ui.py", "Trame UI (TensorViewerApp)"],
    ["tensor_viz/main.py", "Entry point"],
    ["cantilever-beam/", "Original single-dataset FE result data (.pvtu/.vtu, 11 timesteps), used by legacy_scripts/"],
    ["VIP-Lab-Tensors/", "5-dataset collection used by the app (beam, lithium metal, battery, artery, heart); not in the repo"],
    ["legacy_scripts/", "Earlier standalone script iterations, kept for reference"],
    ["outputs/", "Generated images/animations (regenerable)"],
]
t = Table(data, colWidths=[6 * cm, PAGE_WIDTH - 6 * cm])
t.setStyle(TableStyle([
    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1530cc")),
    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
    ("FONTSIZE", (0, 0), (-1, -1), 8),
    ("FONTNAME", (0, 1), (0, -1), "Courier"),
    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f5f5f5")]),
    ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#dddddd")),
    ("VALIGN", (0, 0), (-1, -1), "TOP"),
    ("TOPPADDING", (0, 0), (-1, -1), 3),
    ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
]))
story.append(t)

# ---- References ----
story.append(Paragraph("7. References", styles["H1"]))
_ref_style = ParagraphStyle(name="Ref", parent=styles["Body"], leftIndent=10, spaceAfter=3)
references = [
    "Kitware, <i>trame</i>: Python framework for building interactive web applications. "
    "<font color='#1530cc'>kitware.github.io/trame</font>",
    "Sullivan, C. B. &amp; Kaszynski, A., <i>PyVista: 3D plotting and mesh analysis through a "
    "streamlined interface for VTK</i>, Journal of Open Source Software, 2019. "
    "<font color='#1530cc'>pyvista.org</font>",
    "Schroeder, W., Martin, K. &amp; Lorensen, B., <i>The Visualization Toolkit</i>, Kitware. "
    "<font color='#1530cc'>vtk.org</font>",
    "Harris, C. R. et al., <i>Array programming with NumPy</i>, Nature 585, 2020.",
    "Virtanen, P. et al., <i>SciPy 1.0: fundamental algorithms for scientific computing in Python</i>, "
    "Nature Methods 17, 2020.",
    "Hunter, J. D., <i>Matplotlib: A 2D graphics environment</i>, Computing in Science &amp; "
    "Engineering 9(3), 2007.",
    "4C multiphysics, the finite element solver used to produce every dataset referenced in this guide "
    "(Institute for Computational Mechanics, TUM).",
    "Datasets courtesy of the Visualization Lab (MW2382) course staff: cantilever beam, lithium metal, "
    "simple battery, artery, and heart 4C results.",
]
for i, ref in enumerate(references, start=1):
    story.append(Paragraph(f"[{i}] {ref}", _ref_style))

doc = SimpleDocTemplate(
    OUT_PDF, pagesize=A4,
    leftMargin=MARGIN, rightMargin=MARGIN, topMargin=MARGIN, bottomMargin=MARGIN,
    title="Tensor Viz Reproduction Guide",
)
doc.build(story)
print("Saved:", OUT_PDF)
