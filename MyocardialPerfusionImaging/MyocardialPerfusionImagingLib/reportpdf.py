"""The A4 report layout of the Tarvos PDF / DICOM report: the same layout as the Mergen (Neuro PET) and Taranis
reports (banner across the top of the first page, title and creation time, blocks top to bottom, footer with the
software and "Page i of n"). Copied from Mergen's NeuroPETLib/neuroreport.py (same author, MIT) so that Tarvos does
not depend on Mergen.

    report = PdfReport(path, TITLE, banner="report_banner.png")
    report.heading("Patient and study"); report.keyValues(rows); report.imageRow([qimage]); report.table(...)
    report.finish()                 # the PDF (page count returned)
    report.renderImages(folder)     # the pages as PNG files (DICOM secondary capture pages)

Needs the Qt module "qt" (Slicer's PythonQt) only when drawing.
"""

import datetime
import math
import os

TITLE = "Myocardial perfusion report"
SOFTWARE = "Tarvos Myocardial Perfusion Imaging (3D Slicer)"
DISCLAIMER = ("For research use only. A quantitative help to the reading of the images; it does not replace the "
              "reading of the images by a physician and is not to be used alone for a diagnosis.")
NOT_KNOWN = "-"

# the page (mm)
PAGE_WIDTH_MM, PAGE_HEIGHT_MM = 297.0, 210.0   # landscape A4 (the screens are wide)
LANDSCAPE = PAGE_WIDTH_MM > PAGE_HEIGHT_MM
MARGIN_MM = 12.0
HEADER_MM = 14.0            # the title line and its rule at the top of each page
FOOTER_MM = 9.0             # the software and the page number at the bottom
GAP_MM = 3.0                # between blocks
BANNER_TOP_MM = 6.0         # the first page's banner this far from the top edge (full width)
RESOLUTION_DPI = 300
IMAGE_DPI = 200             # the DICOM report pages (landscape A4 at 200 dpi: 2339 x 1654 pixels)

# colours (r, g, b 0..255)
RULE_COLOR = (90, 103, 112)
DISCLAIMER_COLOR = (200, 0, 0)
HEADING_COLOR = (40, 60, 80)
LABEL_COLOR = (90, 90, 90)
GRID_COLOR = (200, 200, 200)
ZEBRA_COLOR = (244, 246, 248)
HEADER_FILL = (226, 232, 238)


def _qt():
    import qt
    return qt


def colorbarTicks(low, high, count=5):
    """Tick values of a colour bar from low to high (0 among them when it is inside)."""
    if not (isinstance(low, (int, float)) and isinstance(high, (int, float))) or high <= low:
        return [low, high]
    ticks = [low + (high - low) * i / (count - 1) for i in range(count)]
    if low < 0 < high and not any(abs(t) < 1e-9 for t in ticks):
        ticks = sorted(ticks + [0.0])
    return ticks


class PdfReport:
    """An A4 PDF (PAGE_WIDTH_MM x PAGE_HEIGHT_MM) drawn top to bottom in blocks (a block that does not fit goes on the next page):

        report = PdfReport(path, title, banner="banner.jpg")
        report.heading("Patient and scan")
        report.keyValues(rows)
        report.imageGrid(images, columns=3, captions=..., background=(0, 0, 0))
        report.colorbar(rgba, low, high, "t")
        report.table(columns, rows, ...)
        report.paragraph(text)
        report.finish()

    Each block is drawn twice: first to count the pages (the footer's "page i of n"), then for real; the blocks are
    kept as calls and replayed in finish()."""

    def __init__(self, path, title=TITLE, banner=None, created=None):
        """banner: an image file across the top of the first page (None: the title alone)."""
        self.path = path
        self.title = title
        self.banner = banner
        self.created = created or datetime.datetime.now()
        self._blocks = []

    # the blocks (recorded)
    def heading(self, text):
        self._blocks.append(("heading", (text,), {}))

    def keyValues(self, rows, pairs=2):
        self._blocks.append(("keyValues", (rows, pairs), {}))

    def imageGrid(self, images, columns, captions=None, background=(0, 0, 0), cellAspect=1.0, sideLabels=None,
                  rowTitles=None, maxCellMm=None):
        """maxCellMm: the cells at most this wide (mm; the grid centred), else as wide as the page allows."""
        self._blocks.append(("imageGrid", (images, columns), dict(captions=captions, background=background,
                                                                  cellAspect=cellAspect, sideLabels=sideLabels,
                                                                  rowTitles=rowTitles, maxCellMm=maxCellMm)))

    def imageRow(self, images, captions=None, rowTitle=None, maxHeightMm=50.0):
        """Images side by side at one height (each as wide as its aspect asks; no padding), at most maxHeightMm high
        and as wide as the page; the row centred."""
        self._blocks.append(("imageRow", (images,), dict(captions=captions, rowTitle=rowTitle,
                                                         maxHeightMm=maxHeightMm)))

    def colorbar(self, rgba, low, high, title="", labelFormat="{:.1f}"):
        self._blocks.append(("colorbar", (rgba, low, high, title, labelFormat), {}))

    def table(self, columns, rows, swatches=None, emphasis=None, alignRight=None):
        self._blocks.append(("table", (columns, rows), dict(swatches=swatches, emphasis=emphasis,
                                                            alignRight=alignRight)))

    def paragraph(self, text, size=8.5, italic=False, bold=False, color=(0, 0, 0)):
        self._blocks.append(("paragraph", (text,), dict(size=size, italic=italic, bold=bold, color=color)))

    def space(self, mm=GAP_MM):
        self._blocks.append(("space", (mm,), {}))

    def pageBreak(self):
        self._blocks.append(("pageBreak", (), {}))

    def keepWithNext(self):
        """The next two blocks on the same page (a heading with what follows it)."""
        self._blocks.append(("keep", (), {}))

    def finish(self):
        """The PDF written (two passes: the page count, then the pages); the number of pages."""
        import tempfile
        handle, scratch = tempfile.mkstemp(suffix=".pdf")
        os.close(handle)
        try:
            pages = self._draw(scratch, None)
        finally:
            try:
                os.remove(scratch)
            except OSError:
                pass
        return self._draw(self.path, pages)

    def renderImages(self, folder, prefix="page", dpi=IMAGE_DPI):
        """The pages drawn as images (PNG files in folder, white A4 at dpi; two passes like finish()); their paths."""
        pages = len(self._draw(None, None, imageFolder=folder, prefix=None, dpi=dpi))     # counted, not saved
        return self._draw(None, pages, imageFolder=folder, prefix=prefix, dpi=dpi)

    # drawing
    def _draw(self, path, total, imageFolder=None, prefix="page", dpi=RESOLUTION_DPI):
        """Draw the blocks: to the PDF path (the page count returned), or as page images into imageFolder (their
        paths returned)."""
        qt = _qt()
        self._qt, self._total = qt, total
        self._images = None
        if imageFolder is None:
            writer = self._writerFor(qt, path)
            self._scale = RESOLUTION_DPI / 25.4           # device pixels per mm
        else:
            writer = None
            self._images = dict(folder=imageFolder, prefix=prefix, dpi=dpi, paths=[])
            self._scale = dpi / 25.4
        self._writer = writer
        painter = self._painter = qt.QPainter()
        device = writer if writer is not None else self._pageImage()
        if not painter.begin(device):
            raise IOError(f"Could not write {path or imageFolder}")
        self._page = 1
        self._pageTop = MARGIN_MM + HEADER_MM
        try:
            self._renderHints()
            self._startPage()
            blocks = list(self._blocks)
            index = 0
            while index < len(blocks):
                kind, args, kwargs = blocks[index]
                if kind == "keep":
                    # the next two blocks, one more for each keep among them (a heading, a title and its image)
                    following, look, wanted = [], index + 1, 2
                    while look < len(blocks) and len(following) < wanted:
                        if blocks[look][0] == "keep":
                            wanted += 1
                        else:
                            following.append(blocks[look])
                        look += 1
                    need = sum(self._height(*block) for block in following)
                    freshTop = MARGIN_MM + HEADER_MM - 2.0      # where a next page's blocks start (see _startPage)
                    if need <= self._bottom() - freshTop and self._y + need > self._bottom():
                        self._newPage()
                    index += 1
                    continue
                getattr(self, "_" + kind)(*args, **kwargs)
                index += 1
            self._footer()
        finally:
            painter.end()
        if self._images is not None:
            self._savePageImage()
            return list(self._images["paths"])
        return self._page

    def _renderHints(self):
        self._painter.setRenderHint(self._qt.QPainter.Antialiasing, True)
        self._painter.setRenderHint(self._qt.QPainter.SmoothPixmapTransform, True)
        self._painter.setRenderHint(self._qt.QPainter.TextAntialiasing, True)

    def _pageImage(self):
        """A new white page image (A4 at the image dpi; the dpi set so point sizes match the PDF)."""
        qt, dpi = self._qt, self._images["dpi"]
        image = qt.QImage(int(round(PAGE_WIDTH_MM / 25.4 * dpi)), int(round(PAGE_HEIGHT_MM / 25.4 * dpi)),
                          qt.QImage.Format_RGB32)
        image.setDotsPerMeterX(int(round(dpi / 0.0254)))
        image.setDotsPerMeterY(int(round(dpi / 0.0254)))
        image.fill(qt.QColor(255, 255, 255))
        self._images["image"] = image
        return image

    def _savePageImage(self):
        images = self._images
        if images["prefix"] is None:
            images["paths"].append(None)
            return
        path = os.path.join(images["folder"], f"{images['prefix']}_{len(images['paths']) + 1:02d}.png")
        if not images["image"].save(path, "PNG"):
            raise IOError(f"Could not write {path}")
        images["paths"].append(path)

    @staticmethod
    def _writerFor(qt, path):
        """The paged device writing the PDF: a QPdfWriter, else a QPrinter in PDF mode (a Qt wrapping without
        QPdfWriter); A4, no margins, RESOLUTION_DPI."""
        if hasattr(qt, "QPdfWriter"):
            writer = qt.QPdfWriter(path)
            writer.setResolution(RESOLUTION_DPI)
            try:
                writer.setTitle(TITLE)
                writer.setCreator(SOFTWARE)
            except Exception:
                pass
        else:
            writer = qt.QPrinter(qt.QPrinter.HighResolution)
            writer.setOutputFormat(qt.QPrinter.PdfFormat)
            writer.setOutputFileName(path)
            writer.setResolution(RESOLUTION_DPI)
            try:
                writer.setFullPage(True)
            except Exception:
                pass
        try:
            writer.setPageSize(qt.QPageSize(qt.QPageSize.A4))
        except Exception:
            writer.setPageSize(qt.QPagedPaintDevice.A4)
        if LANDSCAPE:
            turns = (lambda: writer.setPageOrientation(qt.QPageLayout.Landscape),
                     lambda: writer.setOrientation(qt.QPrinter.Landscape),
                     lambda: writer.setPageSizeMM(qt.QSizeF(PAGE_WIDTH_MM, PAGE_HEIGHT_MM)))
            for turn in turns:      # whichever this Qt wrapping offers
                try:
                    turn()
                    break
                except Exception:
                    continue
        try:
            writer.setPageMargins(qt.QMarginsF(0, 0, 0, 0))
        except Exception:
            pass
        return writer

    def _mm(self, value):
        return value * self._scale

    def _rect(self, x, y, w, h):
        return self._qt.QRectF(self._mm(x), self._mm(y), self._mm(w), self._mm(h))

    def _font(self, size, bold=False, italic=False):
        font = self._qt.QFont("Helvetica")
        font.setPointSizeF(size)
        font.setBold(bool(bold))
        font.setItalic(bool(italic))
        self._painter.setFont(font)
        return font

    def _pen(self, rgb, width_mm=0.2):
        pen = self._qt.QPen(self._qt.QColor(*rgb))
        pen.setWidthF(self._mm(width_mm))
        self._painter.setPen(pen)

    def _text(self, x, y, w, h, text, flags=None, size=9, bold=False, italic=False, color=(0, 0, 0)):
        qt = self._qt
        self._font(size, bold, italic)
        self._pen(color)
        self._painter.drawText(self._rect(x, y, w, h), int(flags if flags is not None else
                                                          (qt.Qt.AlignLeft | qt.Qt.AlignVCenter)), str(text))

    def _textHeight(self, text, width, size, bold=False, italic=False):
        """Height (mm) of text wrapped in width mm."""
        qt = self._qt
        self._font(size, bold, italic)
        bound = self._painter.boundingRect(self._rect(0, 0, width, 1000), int(qt.Qt.TextWordWrap | qt.Qt.AlignLeft),
                                           str(text))
        return bound.height() / self._scale

    def _width(self):
        return PAGE_WIDTH_MM - 2 * MARGIN_MM

    def _top(self):
        """Where the page's blocks start (below the header; lower on the first page, under the banner)."""
        return getattr(self, "_pageTop", MARGIN_MM + HEADER_MM)

    def _bottom(self):
        return PAGE_HEIGHT_MM - MARGIN_MM - FOOTER_MM

    def _banner(self):
        """The banner image (QImage) or None."""
        image = getattr(self, "_bannerImage", None)
        if image is None and self.banner and os.path.isfile(self.banner):
            image = self._qt.QImage(self.banner)
            image = image if not image.isNull() else None
            self._bannerImage = image
        return image

    def _startPage(self):
        qt = self._qt
        x, w = MARGIN_MM, self._width()
        top = MARGIN_MM
        banner = self._banner() if self._page == 1 else None
        if banner is not None:          # the banner across the whole first page (edge to edge), the title under it
            height = PAGE_WIDTH_MM * banner.height() / float(max(banner.width(), 1))
            self._painter.drawImage(self._rect(0, BANNER_TOP_MM, PAGE_WIDTH_MM, height), banner)
            top = BANNER_TOP_MM + height + 4.0
        self._text(x, top, w * 0.7, 8, self.title, size=13, bold=True, color=HEADING_COLOR)
        self._text(x + w * 0.3, top, w * 0.7, 8, f"Created {self.created.strftime('%d.%m.%Y %H:%M')}",
                   flags=qt.Qt.AlignRight | qt.Qt.AlignVCenter, size=7.5, color=LABEL_COLOR)
        self._pen(RULE_COLOR, 0.4)
        y = top + HEADER_MM - 5
        self._painter.drawLine(qt.QPointF(self._mm(x), self._mm(y)), qt.QPointF(self._mm(x + w), self._mm(y)))
        self._y = self._pageTop = y + 3

    def _footer(self):
        qt = self._qt
        x, w = MARGIN_MM, self._width()
        top = PAGE_HEIGHT_MM - MARGIN_MM - FOOTER_MM + 2
        self._pen(GRID_COLOR, 0.2)
        self._painter.drawLine(qt.QPointF(self._mm(x), self._mm(top)), qt.QPointF(self._mm(x + w), self._mm(top)))
        self._text(x, top + 0.5, w - 25, 4, SOFTWARE, flags=qt.Qt.AlignLeft | qt.Qt.AlignTop, size=7,
                   color=LABEL_COLOR)
        page = f"Page {self._page}" + (f" of {self._total}" if self._total else "")
        self._text(x + w - 25, top + 0.5, 25, 4, page, flags=qt.Qt.AlignRight | qt.Qt.AlignTop, size=7,
                   color=LABEL_COLOR)

    def _newPage(self):
        self._footer()
        if self._images is None:
            self._writer.newPage()
        else:                       # the page image saved, the painter moved to a new one
            self._painter.end()
            self._savePageImage()
            if not self._painter.begin(self._pageImage()):
                raise IOError("Could not draw the next report page.")
            self._renderHints()
        self._page += 1
        self._startPage()

    def _ensure(self, height):
        """A new page when height mm does not fit below (unless the page is still empty)."""
        if self._y + height > self._bottom() and self._y > self._top() + 0.01:
            self._newPage()

    # heights of the blocks (for keeping a heading with what follows)
    def _height(self, kind, args, kwargs):
        if kind == "heading":
            return 8.0
        if kind == "keyValues":
            rows, pairs = args
            return math.ceil(len(rows) / pairs) * self._rowHeight + GAP_MM
        if kind == "imageGrid":
            images, columns = args
            w = self._width() / columns
            w = min(w, kwargs["maxCellMm"]) if kwargs.get("maxCellMm") else w
            rows = math.ceil(len(images) / columns)
            caption = 4.0 if kwargs.get("captions") else 0.0
            return rows * (w * kwargs.get("cellAspect", 1.0) + caption) + GAP_MM
        if kind == "imageRow":
            return self._rowGeometry(args[0], kwargs.get("rowTitle"), kwargs.get("maxHeightMm", 50.0))[0] + \
                (4.0 if kwargs.get("captions") else 0.0) + GAP_MM
        if kind == "colorbar":
            return 12.0
        if kind == "table":
            return 2 * self._tableRow + GAP_MM          # its header and a first row
        if kind == "paragraph":
            return self._textHeight(args[0], self._width(), kwargs.get("size", 8.5), kwargs.get("bold", False),
                                    kwargs.get("italic", False)) + GAP_MM
        if kind == "space":
            return args[0]
        return 0.0

    _rowHeight = 4.8
    _tableRow = 4.6

    def _heading(self, text):
        self._ensure(8.0 + 10.0)
        self._text(MARGIN_MM, self._y, self._width(), 6, text, size=11, bold=True, color=HEADING_COLOR)
        self._pen(GRID_COLOR, 0.2)
        y = self._mm(self._y + 6.5)
        self._painter.drawLine(self._qt.QPointF(self._mm(MARGIN_MM), y),
                               self._qt.QPointF(self._mm(MARGIN_MM + self._width()), y))
        self._y += 8.0

    def _space(self, mm):
        self._y += mm

    def _pageBreak(self):
        if self._y > self._top() + 0.01:
            self._newPage()

    def _keyValues(self, rows, pairs=2):
        qt = self._qt
        lines = math.ceil(len(rows) / pairs)
        self._ensure(lines * self._rowHeight)
        width = self._width() / pairs
        labelWidth = 34.0
        columnFirst = [rows[c * lines:(c + 1) * lines] for c in range(pairs)]     # down the first column first
        for line in range(lines):
            if line % 2 == 0:
                self._painter.fillRect(self._rect(MARGIN_MM, self._y, self._width(), self._rowHeight),
                                       qt.QColor(*ZEBRA_COLOR))
            for c in range(pairs):
                if line >= len(columnFirst[c]):
                    continue
                label, value = columnFirst[c][line]
                x = MARGIN_MM + c * width
                self._text(x + 1.5, self._y, labelWidth, self._rowHeight, label, size=8, bold=True,
                           color=LABEL_COLOR)
                self._text(x + 1.5 + labelWidth, self._y, width - labelWidth - 3, self._rowHeight,
                           self._elided(value, width - labelWidth - 3, 8.5), size=8.5)
            self._y += self._rowHeight
        self._y += GAP_MM

    def _elided(self, text, width, size, bold=False):
        qt = self._qt
        self._font(size, bold)
        metrics = self._painter.fontMetrics()      # the PDF's resolution (not the screen's)
        return metrics.elidedText(str(text), qt.Qt.ElideRight, int(self._mm(width)))

    def _drawImageFit(self, image, x, y, w, h, background):
        qt = self._qt
        if background is not None:
            self._painter.fillRect(self._rect(x, y, w, h), qt.QColor(*background))
        if image is None or image.isNull():
            self._text(x, y, w, h, "not available", flags=qt.Qt.AlignCenter, size=7, color=LABEL_COLOR)
            return
        iw, ih = float(image.width()), float(image.height())
        scale = min(w / iw, h / ih)
        dw, dh = iw * scale, ih * scale
        self._painter.drawImage(self._rect(x + (w - dw) / 2, y + (h - dh) / 2, dw, dh), image)

    def _imageGrid(self, images, columns, captions=None, background=(0, 0, 0), cellAspect=1.0, sideLabels=None,
                   rowTitles=None, maxCellMm=None):
        qt = self._qt
        titleWidth = 6.0 if rowTitles else 0.0
        width = (self._width() - titleWidth) / columns
        left = MARGIN_MM
        if maxCellMm and width > maxCellMm:
            left += (self._width() - titleWidth - columns * maxCellMm) / 2.0      # centred
            width = maxCellMm
        cellH = width * cellAspect
        captionH = 4.0 if captions else 0.0
        rows = math.ceil(len(images) / columns)
        for r in range(rows):
            self._ensure(cellH + captionH)
            if rowTitles and r < len(rowTitles) and rowTitles[r]:
                self._painter.save()
                self._font(8, True)
                self._pen(LABEL_COLOR)
                center = qt.QPointF(self._mm(left + titleWidth / 2), self._mm(self._y + cellH / 2))
                self._painter.translate(center)
                self._painter.rotate(-90)
                self._painter.drawText(qt.QRectF(-self._mm(cellH / 2), -self._mm(titleWidth / 2), self._mm(cellH),
                                                 self._mm(titleWidth)), int(qt.Qt.AlignCenter), str(rowTitles[r]))
                self._painter.restore()
            for c in range(columns):
                i = r * columns + c
                if i >= len(images):
                    break
                x = left + titleWidth + c * width
                pad = 0.6
                self._drawImageFit(images[i], x + pad, self._y, width - 2 * pad, cellH, background)
                labels = sideLabels[i] if sideLabels and i < len(sideLabels) else None
                if labels:
                    dark = background is not None and sum(background) < 384
                    color = (255, 255, 255) if dark else (0, 0, 0)
                    self._text(x + pad + 1, self._y, 6, cellH, labels[0], flags=qt.Qt.AlignLeft | qt.Qt.AlignVCenter,
                               size=9, bold=True, color=color)
                    self._text(x + width - pad - 7, self._y, 6, cellH, labels[1],
                               flags=qt.Qt.AlignRight | qt.Qt.AlignVCenter, size=9, bold=True, color=color)
                if captions and i < len(captions) and captions[i]:
                    self._text(x, self._y + cellH, width, captionH, captions[i], flags=qt.Qt.AlignCenter, size=7.5,
                               color=LABEL_COLOR)
            self._y += cellH + captionH
        self._y += GAP_MM

    ROW_GAP_MM = 1.5

    def _rowGeometry(self, images, rowTitle, maxHeightMm):
        """(row height, [(width, height)], left) of an image row: one scale (mm per pixel) for all its images (slices
        sampled at one spacing keep their sizes against each other), the row at most maxHeightMm high and as wide as
        the page."""
        titleWidth = 6.0 if rowTitle else 0.0
        sizes = [(float(image.width()), float(image.height())) if image is not None and not image.isNull()
                 and image.width() > 0 and image.height() > 0 else (1.0, 1.0) for image in images]
        gaps = self.ROW_GAP_MM * max(len(images) - 1, 0)
        available = self._width() - titleWidth - gaps
        scale = min(available / max(sum(w for w, _ in sizes), 1e-6),
                    float(maxHeightMm) / max(max((h for _, h in sizes), default=1.0), 1e-6))
        cells = [(w * scale, h * scale) for w, h in sizes]
        height = max((h for _, h in cells), default=0.0)
        used = sum(w for w, _ in cells) + gaps
        left = MARGIN_MM + titleWidth + (self._width() - titleWidth - used) / 2.0
        return height, cells, left

    def _imageRow(self, images, captions=None, rowTitle=None, maxHeightMm=50.0):
        qt = self._qt
        height, cells, left = self._rowGeometry(images, rowTitle, maxHeightMm)
        captionH = 4.0 if captions else 0.0
        self._ensure(height + captionH)
        if rowTitle:
            self._painter.save()
            self._font(8, True)
            self._pen(LABEL_COLOR)
            center = qt.QPointF(self._mm(left - 3.5), self._mm(self._y + height / 2))
            self._painter.translate(center)
            self._painter.rotate(-90)
            self._painter.drawText(qt.QRectF(-self._mm(height / 2), -self._mm(3.0), self._mm(height), self._mm(6.0)),
                                   int(qt.Qt.AlignCenter), str(rowTitle))
            self._painter.restore()
        x = left
        for index, (image, (width, imageHeight)) in enumerate(zip(images, cells)):
            self._drawImageFit(image, x, self._y + (height - imageHeight) / 2.0, width, imageHeight, None)
            if captions and index < len(captions) and captions[index]:
                self._text(x, self._y + height, width, captionH, captions[index], flags=qt.Qt.AlignCenter, size=7.5,
                           color=LABEL_COLOR)
            x += width + self.ROW_GAP_MM
        self._y += height + captionH + GAP_MM

    def _colorbar(self, rgba, low, high, title="", labelFormat="{:.1f}"):
        qt = self._qt
        height = 12.0
        self._ensure(height)
        barW, barH = min(110.0, self._width() * 0.6), 3.5
        x = MARGIN_MM + (self._width() - barW) / 2
        y = self._y + 1.0
        bar = qt.QImage(max(len(rgba), 1), 1, qt.QImage.Format_RGB32)      # one pixel per colour, stretched
        for i, (r, g, b, a) in enumerate(rgba):
            bar.setPixel(i, 0, qt.QColor(int(round(255 * r)), int(round(255 * g)), int(round(255 * b))).rgb())
        self._painter.setRenderHint(qt.QPainter.SmoothPixmapTransform, False)
        self._painter.drawImage(self._rect(x, y, barW, barH), bar)
        self._painter.setRenderHint(qt.QPainter.SmoothPixmapTransform, True)
        self._pen((60, 60, 60), 0.15)
        self._painter.drawRect(self._rect(x, y, barW, barH))
        if title:
            self._text(x - 42, y - 1, 40, barH + 2, title, flags=qt.Qt.AlignRight | qt.Qt.AlignVCenter, size=8,
                       bold=True)
        for tick in colorbarTicks(low, high):
            if high <= low:
                break
            tx = x + barW * (tick - low) / (high - low)
            self._pen((60, 60, 60), 0.15)
            self._painter.drawLine(qt.QPointF(self._mm(tx), self._mm(y + barH)),
                                   qt.QPointF(self._mm(tx), self._mm(y + barH + 1.0)))
            self._text(tx - 10, y + barH + 1.0, 20, 4, labelFormat.format(tick), flags=qt.Qt.AlignCenter, size=7)
        self._y += height

    def _table(self, columns, rows, swatches=None, emphasis=None, alignRight=None):
        """columns: names; rows: lists of texts; swatches: (r, g, b 0..1) or None per row (a colour box before the
        first column); emphasis: per row {column index: (r, g, b 0..255)} drawn bold in that colour."""
        qt = self._qt
        size = 7.5
        swatchW = 4.0 if swatches else 0.0
        alignRight = alignRight if alignRight is not None else [c > 0 for c in range(len(columns))]
        # column widths: the widest text of each column, the first one taking what is left
        widths = []
        for c, name in enumerate(columns):
            texts = [str(name)] + [str(row[c]) for row in rows if c < len(row)]
            self._font(size, True)
            metrics = self._painter.fontMetrics()
            widths.append(max(metrics.horizontalAdvance(t) if hasattr(metrics, "horizontalAdvance")
                              else metrics.width(t) for t in texts) / self._scale + 3.0)
        available = self._width() - swatchW
        rest = sum(widths[1:])
        if rest + widths[0] > available:
            widths[0] = max(30.0, available - rest)
        else:
            extra = available - rest - widths[0]
            widths[0] += extra * 0.5
            for c in range(1, len(widths)):
                widths[c] += extra * 0.5 / max(len(widths) - 1, 1)
        rowH = self._tableRow

        def header():
            self._painter.fillRect(self._rect(MARGIN_MM, self._y, self._width(), rowH), qt.QColor(*HEADER_FILL))
            x = MARGIN_MM + swatchW
            for c, name in enumerate(columns):
                flags = (qt.Qt.AlignRight if alignRight[c] else qt.Qt.AlignLeft) | qt.Qt.AlignVCenter
                self._text(x + 1, self._y, widths[c] - 2, rowH, name, flags=flags, size=size, bold=True)
                x += widths[c]
            self._y += rowH

        self._ensure(2 * rowH)
        header()
        for r, row in enumerate(rows):
            if self._y + rowH > self._bottom():
                self._newPage()
                header()
            if r % 2 == 1:
                self._painter.fillRect(self._rect(MARGIN_MM, self._y, self._width(), rowH), qt.QColor(*ZEBRA_COLOR))
            if swatches and r < len(swatches) and swatches[r] is not None:
                rr, gg, bb = (int(round(255 * v)) for v in swatches[r][:3])
                self._painter.fillRect(self._rect(MARGIN_MM + 0.8, self._y + 0.8, swatchW - 1.6, rowH - 1.6),
                                       qt.QColor(rr, gg, bb))
            marks = (emphasis[r] if emphasis and r < len(emphasis) else None) or {}
            x = MARGIN_MM + swatchW
            for c in range(len(columns)):
                text = str(row[c]) if c < len(row) and row[c] is not None else ""
                flags = (qt.Qt.AlignRight if alignRight[c] else qt.Qt.AlignLeft) | qt.Qt.AlignVCenter
                color = marks.get(c)
                self._text(x + 1, self._y, widths[c] - 2, rowH, self._elided(text, widths[c] - 2, size, bool(color)),
                           flags=flags, size=size, bold=bool(color), color=color or (0, 0, 0))
                x += widths[c]
            self._y += rowH
        self._pen(GRID_COLOR, 0.2)
        self._painter.drawLine(qt.QPointF(self._mm(MARGIN_MM), self._mm(self._y)),
                               qt.QPointF(self._mm(MARGIN_MM + self._width()), self._mm(self._y)))
        self._y += GAP_MM

    def _paragraph(self, text, size=8.5, italic=False, bold=False, color=(0, 0, 0)):
        qt = self._qt
        height = self._textHeight(text, self._width(), size, bold, italic)
        self._ensure(min(height, self._bottom() - self._top()))
        self._text(MARGIN_MM, self._y, self._width(), height + 1, text,
                   flags=qt.Qt.AlignLeft | qt.Qt.AlignTop | qt.Qt.TextWordWrap, size=size, bold=bold, italic=italic,
                   color=color)
        self._y += height + GAP_MM
