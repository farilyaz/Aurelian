"""From the repository root run with reportlab and pillow. All figures are saved trial outputs."""

from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.colors import HexColor
from reportlab.lib.utils import simpleSplit
from PIL import Image

C = Canvas("PapyrusDrift.pdf", pagesize=(612, 792), invariant=1)
C.setTitle("Keeping a virtual trace on the intended papyrus sheet")
C.setAuthor("PapyrusDrift contributors")
ink = "#16333B"
teal = "#096D68"
rust = "#A03920"
gray = "#48626A"


def text(x, y, s, size=11, color=ink, font="Helvetica"):
    C.setFillColor(HexColor(color))
    C.setFont(font, size)
    C.drawString(x, 792 - y, s)


def rect(x, y, w, h, color):
    C.setFillColor(HexColor(color))
    C.rect(x, 792 - y - h, w, h, stroke=0, fill=1)


def para(y, s, w=524, x=44, size=11, color=ink):
    for line in simpleSplit(s, "Helvetica", size, w):
        text(x, y, line, size, color)
        y += size * 1.38
    return y


def start(n, tag, title):
    if n > 1:
        C.showPage()
    rect(0, 0, 612, 6, teal)
    text(44, 37, "VESUVIUS CHALLENGE    /    DECEMBER 2026", 9, teal, "Helvetica-Bold")
    text(410, 37, tag, 9, gray, "Helvetica-Bold")
    rect(44, 751, 524, 0.7, "#C9D7D4")
    text(
        44,
        770,
        "PROGRESS PRIZES     /     VIRTUAL UNWRAPPING                                      PAPYRUSDRIFT   /   OPEN SOURCE",
        8,
        gray,
    )
    text(535, 770, f"{n:02} / 06", 9, teal, "Helvetica-Bold")
    text(44, 83, title, 25, ink, "Times-Bold")


def heading(y, s):
    text(44, y, s, 14, teal, "Helvetica-Bold")


def figure(file, y, h):
    w0, h0 = Image.open(file).size
    k = min(524 / w0, h / h0)
    C.drawImage(file, (612 - w0 * k) / 2, 792 - y - h0 * k, w0 * k, h0 * k, mask="auto")


def table(y, header, rows, widths):
    for i, row in enumerate([header, *rows]):
        rect(
            44, y - 15, 524, 23, teal if i == 0 else ("#E8F1EE" if i % 2 else "#F5F7F6")
        )
        x = 51
        for j, (s, w) in enumerate(zip(row, widths)):
            font = "Helvetica-Bold" if i == 0 else "Helvetica"
            assert C.stringWidth(s, font, 9.5) < w - 6, s
            text(x, y, s, 9.5, "#FFFFFF" if not i else ink, font)
            x += w
        y += 23


start(1, "01    /    CONTRIBUTION", "Keeping a trace on the intended papyrus sheet")
para(
    119,
    "A tracer can follow papyrus continuously while crossing into another winding. Our tool lets a segmenter inspect a suspect region in CT, mark the wrong branch and preview an editable surface before flattening it.",
    size=13,
)
figure("figures/fibers.png", 190, 279)
para(
    485,
    "PHerc0306B, trace f0. The five-slice CT mean uses the same coordinates and contrast before and after masking. This selected example removes 2,217 of 13,866 cells at the more aggressive setting.",
    size=9.5,
    color=gray,
)
heading(546, "A conservative review on PHerc0139")
for x, p, label in [
    (44, "98.5%", "near cells retained"),
    (222, "32.8%", "far cells removed"),
    (400, "120", "simulated decisions"),
]:
    text(x, 591, p, 30, teal, "Times-Bold")
    text(x, 610, label, 10, gray)
para(
    645,
    "Near and far mean under 3 and over 8 voxels of normal displacement from the reference. We excluded checkpoint neighborhoods. The reference can cross layers. Decisions were simulated.",
)
para(
    708,
    "The contribution is a working mesh editor and a conditional restart. We found no verified new text.",
    size=11,
    color=rust,
)
start(2, "02    /    REVIEW WORKFLOW", "Inspect a crossing before cutting the mesh")
figure("figures/comparison.png", 99, 545)
para(
    665,
    "Five selected failure regions. Each row compares intersections on identical XY crops. Orange and cyan show mesh edges. Teal and red in the mesh maps indicate near and far cells. A blank overlay can indicate a removed region.",
    size=10,
)
para(
    720,
    "Open tools/review.html locally to inspect adjacent slices and export decisions.",
    size=10,
    color=teal,
)
start(3, "03    /    TRACING", "A better seed can change the entire trace")
figure("figures/seeds.png", 98, 442)
para(
    564,
    "PHerc0814. We kept the same 7 by 7 orientation estimate and moved the start from the patch average to the selected vertex. The three illustrated sites had large initial displacements.",
)
table(
    631,
    ["Seven starts", "Failed", "Grown", "Scored", "Near", "Far"],
    [
        ["Patch mean", "2", "20,888", "18,456", "13,147", "4,467"],
        ["Selected vertex", "1", "26,166", "22,974", "19,462", "2,525"],
    ],
    [132, 66, 86, 86, 82, 72],
)
para(
    711,
    "The other four sites gained only 122 near cells and added 357 far cells. A better starting position does not guarantee that the trace will stay on the correct winding.",
    size=10,
    color=rust,
)
start(4, "04    /    RESTART TESTS", "What happens when a trace stops growing?")
para(
    117,
    "If fewer than 50 cells survive, a rotated stencil can find a different opening. A second option uses a known 5 by 5 mesh patch. At least seven connected points including the center must be supported by the surface prediction. The patch has extra information, so we score it separately.",
)
heading(202, "Four historical stalls")
table(
    233,
    ["Site", "Prior cells", "Patch start", "Final", "Scored", "Near", "Far"],
    [
        ["PHerc0814 g0", "5", "21", "3,334", "3,228", "2,675", "300"],
        ["PHerc0139 w031", "4", "23", "147", "97", "73", "5"],
        ["PHerc0306B 0", "8", "0", "0", "0", "0", "0"],
        ["PHerc1447 4", "3", "18", "5,468", "5,406", "3,284", "541"],
    ],
    [120, 70, 75, 65, 65, 65, 64],
)
para(
    353,
    "The first two cases motivated the transfer test. Patch growth recovered one of two additional stalls. On PHerc0306B only rotation grew a substantial mesh. Of 5,961 scored cells in that run, 2,230 were far. Growth alone is insufficient evidence of success.",
)
heading(440, "What if the original trace already works?")
table(
    470,
    ["Site", "Original near", "Patch near", "Original far", "Patch far"],
    [
        ["PHerc0211 1", "4,615", "4,633", "106", "126"],
        ["PHerc0841 2", "914", "Failed", "1,789", "Failed"],
        ["PHerc0841 3", "1,188", "1,700", "2,255", "1,978"],
        ["PHerc1447 5", "3,550", "3,774", "149", "97"],
    ],
    [125, 105, 95, 105, 94],
)
para(
    592,
    "At PHerc1447 site 5 the patch added 224 near cells and reduced far cells by 52. At PHerc0841 site 2 it could not initialize. Keep the original trace when it is already viable.",
    color=teal,
)
para(
    664,
    "Scoring excludes the central 7 by 7 grid and corresponding reference neighborhood. The starting geometry and evaluation come from the same mesh. Triangle checks and exclusions for each run are in tools/patch_compare.csv and tools/patch_report.md.",
    size=10,
    color=gray,
)
start(5, "05    /    TRANSFER", "Twelve windows on PHerc0139")
figure("figures/transfer.png", 100, 411)
para(
    538,
    "Eleven windows grew. The original attempt at w031 stalled at four cells. Only three of twelve reference windows reached 90% agreement with the surface prediction. These windows favor readable regions.",
)
table(
    618,
    ["Mask threshold", "Near retained", "Far removed", "Grid shifts passing"],
    [
        ["0.10", "16,741 / 17,217", "2,903 / 6,096", "15 / 16"],
        ["0.25", "16,959 / 17,217", "2,002 / 6,096", "16 / 16"],
    ],
    [120, 135, 130, 139],
)
para(
    695,
    "The targets were at least 95% near retention and 20% far removal, pooled. One window, w051, retained just 41.4% of near cells at 0.25. Inspect individual regions before accepting any cut.",
    size=10,
    color=rust,
)

start(6, "06    /    REPRODUCTION", "Run the workflow on the saved meshes")
heading(128, "1    Inspect the CT")
para(
    157,
    "Extract the repository and open tools/review.html locally. Follow the mesh through nine neighboring XY sections at each proposed cut. Save the decisions as CSV. The example starts with simulated votes. Open tools/new_review.html for a blank grid on a different mesh.",
)
heading(258, "2    Preview and export")
para(
    288,
    "Use the README commands to generate a preview from a mesh and votes. Adjacent vertices share the influence of decisions, with lower weight across sharp bends. Check every unanchored region before exporting. The editor writes a new tifxyz mesh with holes and preserves the input.",
)
heading(391, "3    Verify the evidence")
para(
    420,
    "From the repository root, install tools/requirements.txt and run python tools/verify.py. The tests recompute the result tables from saved meshes and offsets. GUIDE.md covers full scan access. The online tracer requires a compatible native VCD decoder.",
)
heading(525, "Interpretation")
para(
    553,
    "Our baseline is our own tracer. The simulated votes and scores share a reference. No independent human time savings, improvement over a community tracer or newly readable text has been established.",
)
para(
    638,
    "Data from Angelotti et al., Vesuvius Challenge - CT Scans of Herculaneum Papyri. Scan-derived examples and figures are adapted under CC BY-NC 4.0. See DATA.md for sources and modifications. Original software is MIT licensed.",
    size=10,
    color=gray,
)
text(44, 715, "github.com/farilyaz/PapyrusDrift", 12, teal, "Helvetica-Bold")
C.linkURL("https://github.com/farilyaz/PapyrusDrift", (44, 72, 260, 93))
C.save()
