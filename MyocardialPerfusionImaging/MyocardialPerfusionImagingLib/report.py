"""Tarvos report: the perfusion and gated review screens with their details, as a PDF or as DICOM pages.

The report (landscape A4) has the layout of the Mergen and Taranis reports (reportpdf.PdfReport, the Tarvos report banner on the
first page):

    Patient and study   name, ID, birth date, sex, weight, study date, scanner (DICOM of the MPI studies)
    Studies             each study (Study 1 / Study 2 with their roles): series, acquisition, radiopharmaceutical,
                        injected activity, gated sequence
    Results             LV cavity and myocardium volumes (Myocardium), EDV / ESV / EF (Gated Review), TID
    Perfusion           stress-rest: the slices (STRESS-REST SLICES), the polar maps (STRESS REST POLAR) and both 3D
                        uptake views; one study: its slices, then its polar map and 3D uptake view side by side
    Gated review        the Gated Review screen of each gated study at end-diastole and at end-systole, the 3D view
                        zoomed in (GATED_3D_ZOOM) while it is taken
    Comment             optional, typed when saving

The screens are taken as the user sees them (the same windows, colours, overlays and scores): the hub shows each
step and layout for a moment and goes back to the step that was open. Steps that are not ready are left out.
DICOM: the pages as Secondary Capture images (one per page) in the patient's study, written to the DICOM export
folder and added to the DICOM database, or to Castor when the Castor DICOM Browser is in use. Research use only.
"""

import datetime
import logging
import os
import tempfile

from MyocardialPerfusionImagingLib import dicomexport
from MyocardialPerfusionImagingLib import reportpdf as rp

_MODULE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# ---------------------------------------------------------------------------
# Settings of this file: edit the values here.
# ---------------------------------------------------------------------------
REPORT_BANNER_PATH = os.path.join(_MODULE_DIR, "Resources", "Images", "report_banner.png")
SETTING_REPORT_FOLDER = "MyocardialPerfusionImaging/ReportFolder"
SETTLE_MS = 800                 # wait after a screen is shown (its panels re-fit and render) before it is taken
SCREEN_MAX_HEIGHT_MM = 130.0    # a screen in the report at most this high (landscape A4: a page with its title)
VIEWS_MAX_HEIGHT_MM = 110.0     # polar map / 3D views cut out of a screen, side by side
GATED_3D_ZOOM = 1.6             # the gated 3D view zoomed in this much while it is taken (then put back)
GATED_CAMERA_SETTLE_MS = 1300   # Gated Review places its 3D camera again 400 and 1200 ms after showing a layout
HUB_MODULE = "MyocardialPerfusionImaging"
STRESS, REST = "stress", "rest"
GATED_MODE = "{slot}Gated"

TOOLTIPS = {
    "pdf": ("<b>Save report as PDF</b><br>A4 report under the Tarvos banner: the patient and the studies, LV volumes, "
            "EDV / ESV / EF and TID, the Perfusion screens (stress-rest slices and polar maps) and the Gated Review "
            "screen of each gated study. The screens are taken as they look now (each is shown for a moment)."),
    "dicom": ("<b>Save report as DICOM</b><br>The same report, its pages as images (DICOM Secondary Capture, one per "
              "page) in the patient's study, under a series name you choose; added to the DICOM database or "
              "Castor, from where it can be sent to a PACS."),
}


class ReportError(dicomexport.ExportError):
    pass


def _slicer():
    import slicer
    return slicer


# --- small helpers --------------------------------------------------------------------------------------------
def _date(text):
    text = "".join(c for c in str(text or "") if c.isdigit())[:8]
    if len(text) != 8:
        return None
    try:
        return datetime.date(int(text[:4]), int(text[4:6]), int(text[6:8]))
    except ValueError:
        return None


def _time(text):
    text = "".join(c for c in str(text or "").split(".")[0] if c.isdigit())
    if len(text) < 4:
        return ""
    return f"{text[:2]}:{text[2:4]}"


def _formatDate(text):
    date = _date(text)
    return date.strftime("%d.%m.%Y") if date else rp.NOT_KNOWN


def _personName(value):
    text = str(value or "").split("=")[0]
    return " ".join(p.strip() for p in text.split("^") if p.strip()) or rp.NOT_KNOWN


def _value(value, unit=""):
    if value in (None, ""):
        return rp.NOT_KNOWN
    return f"{value}{(' ' + unit) if unit else ''}"


def _number(text):
    try:
        return float(text)
    except (TypeError, ValueError):
        return None


def _header(node):
    """pydicom dataset (no pixels) of the first DICOM file of a volume / gated sequence, or None."""
    files = dicomexport.dicomFiles(node) if node is not None else []
    if not files:
        return None
    try:
        import pydicom
        return pydicom.dcmread(files[0], stop_before_pixels=True)
    except Exception:
        logging.warning(f"MPI report: could not read {files[0]}", exc_info=True)
        return None


def _get(dataset, keyword):
    value = dataset.get(keyword) if dataset is not None else None
    return "" if value is None else str(value).strip()


def _radiopharmaceutical(dataset):
    """(radiopharmaceutical text, injected MBq text, injection time) of a DICOM header."""
    sequence = dataset.get("RadiopharmaceuticalInformationSequence") if dataset is not None else None
    if not sequence:
        return rp.NOT_KNOWN, rp.NOT_KNOWN, ""
    item = sequence[0]
    from MyocardialPerfusionImagingLib import studies as studiesLib
    text = studiesLib.radiopharmaceuticalText(item) or rp.NOT_KNOWN
    dose = _number(getattr(item, "RadionuclideTotalDose", None))
    activity = f"{dose / 1e6:.0f} MBq ({dose / 1e6 / 37.0:.1f} mCi)" if dose and dose > 0 else rp.NOT_KNOWN
    injected = _time(getattr(item, "RadiopharmaceuticalStartTime", "") or
                     str(getattr(item, "RadiopharmaceuticalStartDateTime", "") or "")[8:])
    return text, activity, injected


# --- the studies and their results ------------------------------------------------------------------------------
def _widget(moduleName):
    slicer = _slicer()
    module = getattr(slicer.modules, moduleName.lower(), None)
    return module.widgetRepresentation().self() if module is not None else None


def studyPair():
    from MyocardialPerfusionImagingLib import session
    pair = session.stressRestStudies()
    return {STRESS: pair.get("stress"), REST: pair.get("rest")}, session.slotTitles(pair)


def patientRows():
    """(label, value) rows of the patient and the study (DICOM of the MPI studies, else the case)."""
    from MyocardialPerfusionImagingLib import case as caseLib
    _, node = dicomexport.referenceFile()
    dataset = _header(node)
    caseName, caseId, _ = caseLib.currentCase()
    weight = _number(_get(dataset, "PatientWeight"))
    scanner = " ".join(v for v in (_get(dataset, "Manufacturer"), _get(dataset, "ManufacturerModelName")) if v)
    return [
        ("Patient", _personName(_get(dataset, "PatientName")) if dataset is not None else _value(caseName)),
        ("Patient ID", _value(_get(dataset, "PatientID") or caseId)),
        ("Birth date", _formatDate(_get(dataset, "PatientBirthDate"))),
        ("Age / sex", f"{_get(dataset, 'PatientAge').lstrip('0') or rp.NOT_KNOWN} / "
                      f"{_get(dataset, 'PatientSex') or rp.NOT_KNOWN}"),
        ("Weight", f"{weight:g} kg" if weight else rp.NOT_KNOWN),
        ("Study date", _formatDate(_get(dataset, "StudyDate"))),
        ("Study", _value(_get(dataset, "StudyDescription"))),
        ("Accession number", _value(_get(dataset, "AccessionNumber"))),
        ("Institution", _value(_get(dataset, "InstitutionName"))),
        ("Scanner", _value(scanner)),
    ]


def _gatedSequence(study):
    try:
        import MPIGatedQC
        return MPIGatedQC.gatedSequenceOf(study)
    except Exception:
        return None


def studyRows(pair, titles):
    """Rows of the Studies table."""
    rows = []
    for slot in (STRESS, REST):
        study = pair.get(slot)
        if study is None:
            continue
        dataset = _header(study)
        tracer, activity, injected = _radiopharmaceutical(dataset)
        acquired = " ".join(v for v in (_formatDate(_get(dataset, "AcquisitionDate") or _get(dataset, "SeriesDate")),
                                        _time(_get(dataset, "AcquisitionTime") or _get(dataset, "SeriesTime")))
                            if v and v != rp.NOT_KNOWN) or rp.NOT_KNOWN
        sequence = _gatedSequence(study)
        gated = f"{sequence.GetNumberOfDataNodes()} frames" if sequence is not None else "none"
        rows.append([titles[slot], study.GetName(), acquired, tracer,
                     activity + (f" at {injected}" if injected and activity != rp.NOT_KNOWN else ""), gated])
    return rows


def _attribute(segmentation, key):
    value = segmentation.GetAttribute(key) if segmentation is not None else None
    return value if value not in (None, "") else rp.NOT_KNOWN


def resultRows(pair, titles, gatedData):
    """Rows of the Results table: LV volumes of Myocardium and EDV / ESV / EF of Gated Review."""
    from MyocardialPerfusionImagingLib import session
    rows = []
    for slot in (STRESS, REST):
        study = pair.get(slot)
        if study is None:
            continue
        segmentation = session.myocardiumForStudy(study)
        myocardium = _attribute(segmentation, "MPI.MyocardiumMl")
        grams = _attribute(segmentation, "MPI.MyocardiumG")
        phases = gatedData.get(slot)
        if phases:
            edv, esv, ef = f"{phases[0]:.0f}", f"{phases[1]:.0f}", f"{phases[2]:.0f}"
        else:
            edv = esv = ef = rp.NOT_KNOWN
        rows.append([titles[slot], _attribute(segmentation, "MPI.LVCavityMl"),
                     myocardium + (f" ({grams} g)" if grams != rp.NOT_KNOWN else ""), edv, esv, ef])
    return rows


def tidText(pair):
    """'TID (stress / rest LV cavity volume): 1.08' for a stress-rest exam with both cavity volumes, else ''."""
    from MyocardialPerfusionImagingLib import session
    if not session.isStressRest({"stress": pair.get(STRESS), "rest": pair.get(REST)}):
        return ""
    volumes = []
    for slot in (STRESS, REST):
        segmentation = session.myocardiumForStudy(pair.get(slot))
        try:
            volumes.append(float(segmentation.GetAttribute("MPI.LVCavityMlExact")
                                 or segmentation.GetAttribute("MPI.LVCavityMl")))
        except (AttributeError, TypeError, ValueError):
            return ""
    if volumes[1] <= 0:
        return ""
    return f"TID (transient ischemic dilation, stress / rest LV cavity volume): {volumes[0] / volumes[1]:.2f}"


# --- taking the screens ---------------------------------------------------------------------------------------------
def _wait(ms):
    import qt
    loop = qt.QEventLoop()
    qt.QTimer.singleShot(int(ms), loop.quit)
    loop.exec_()


def _screen():
    """The view area once the panels settled (re-fit to their size and rendered), as a QImage."""
    slicer = _slicer()
    slicer.app.processEvents()
    _wait(SETTLE_MS)
    grabs = dicomexport.grabScreens()     # renders every view first
    return grabs[0][1] if grabs else None


def _crop(full, viewport, widget):
    """The part of the view area grab showing widget (a view of the layout), or a grab of the widget alone."""
    import ctk
    import qt
    if widget is None or not widget.visible:
        return None
    try:
        if viewport.isAncestorOf(widget):
            ratio = full.width() / float(max(viewport.width, 1))
            corner = widget.mapTo(viewport, qt.QPoint(0, 0))
            image = full.copy(int(round(corner.x() * ratio)), int(round(corner.y() * ratio)),
                              int(round(widget.width * ratio)), int(round(widget.height * ratio)))
            if not image.isNull():
                return image
    except Exception:
        logging.warning("MPI report: could not cut a view out of the screen", exc_info=True)
    image = ctk.ctkWidgetsUtils.grabWidget(widget)
    return image if image is not None and not image.isNull() else None


def _views():
    """(view area grab, view area widget) once the panels settled."""
    slicer = _slicer()
    slicer.app.processEvents()
    _wait(SETTLE_MS)
    grabs = dicomexport.grabScreens()     # renders every view first
    return (grabs[0][1] if grabs else None), slicer.app.layoutManager().viewport()


def _polarWidget(tag):
    from MyocardialPerfusionImagingLib.display import existingPanel, polarPanelState
    panel = existingPanel(polarPanelState(tag))
    return panel.widget if panel is not None else None


def _threeDView(tag):
    from MyocardialPerfusionImagingLib.views import threeDWidgetByTag
    widget = threeDWidgetByTag(tag)
    return widget.threeDView() if widget is not None else None


def _perfusionScreens(review, progress):
    """[(title, [QImage], captions)] of the Perfusion step: the slices on their own, the polar maps, the 3D uptake."""
    from MyocardialPerfusionImagingLib.views import PERFUSION_3D_VIEW, PERFUSION_3D_VIEW_REST, POLAR_TAG
    entries = []

    def show(mode):
        if not review.modeAvailable(mode):
            return False
        if progress:
            progress(f"Perfusion: {review.modeText(mode)}")
        review.showResults(mode)
        return True

    ready = review.readyStudies()
    if len(ready) == 2:
        if show("stressRestSlices"):
            image = _screen()
            if image is not None:
                entries.append((review.modeText("stressRestSlices"), [image], None))
        if show("stressRestPolar"):
            image = _screen()
            if image is not None:
                entries.append((review.modeText("stressRestPolar"), [image], None))
        if show("stressRestPerf"):
            full, viewport = _views()
            if full is not None:
                pairs = [(review.slotTitle(STRESS), _crop(full, viewport, _threeDView(PERFUSION_3D_VIEW))),
                         (review.slotTitle(REST), _crop(full, viewport, _threeDView(PERFUSION_3D_VIEW_REST)))]
                pairs = [(title, image) for title, image in pairs if image is not None]
                if pairs:
                    entries.append(("3D uptake", [image for _, image in pairs], [title for title, _ in pairs]))
    elif ready:
        slot = ready[0]
        if show(f"{slot}Slices"):
            image = _screen()
            if image is not None:
                entries.append((review.modeText(f"{slot}Slices"), [image], None))
        if show(f"{slot}Perf"):
            full, viewport = _views()
            if full is not None:
                pairs = [("Polar map", _crop(full, viewport, _polarWidget(POLAR_TAG))),
                         ("3D uptake", _crop(full, viewport, _threeDView(PERFUSION_3D_VIEW)))]
                pairs = [(title, image) for title, image in pairs if image is not None]
                if pairs:
                    entries.append((f"{review.slotTitle(slot).capitalize()}: polar map and 3D uptake",
                                    [image for _, image in pairs], [title for title, _ in pairs]))
    return entries


class _Zoomed:
    """The gated 3D view of a study zoomed in by GATED_3D_ZOOM while the report takes it; the camera back after."""

    def __init__(self, slot):
        self.cameras = []
        try:
            from MyocardialPerfusionImagingLib.views import gatedTags
            view = _threeDView(gatedTags(slot)["3d"])
            if view is not None:
                renderer = view.renderWindow().GetRenderers().GetFirstRenderer()
                self.cameras = [renderer.GetActiveCamera()] if renderer is not None else []
        except Exception:
            logging.warning("MPI report: no gated 3D view to zoom", exc_info=True)

    def __enter__(self):
        self.saved = [(c, c.GetParallelScale(), c.GetViewAngle()) for c in self.cameras]
        for camera in self.cameras:
            camera.Zoom(GATED_3D_ZOOM)
        return self

    def __exit__(self, *args):
        for camera, scale, angle in self.saved:
            camera.SetParallelScale(scale)
            camera.SetViewAngle(angle)
        return False


def captureScreens(progress=None):
    """({"perfusion": [(title, [QImage], captions)], "gated": [...]}, {slot: (EDV, ESV, EF)}): each ready screen
    shown for a moment and taken; the step shown before (and the module) come back afterwards."""
    slicer = _slicer()
    from MyocardialPerfusionImagingLib import session
    screens = {"perfusion": [], "gated": []}
    phases = {}
    previousModule = slicer.util.selectedModule()
    previousStep = session.currentStep()
    if previousModule != HUB_MODULE:
        slicer.util.selectModule(HUB_MODULE)
    hub = _widget(HUB_MODULE)
    try:
        review = _widget("MPIReview")
        if review is not None:
            hub.showStep("perfusion")
            review.loadOutputs()
            screens["perfusion"] = _perfusionScreens(review, progress)
        gated = _widget("MPIGated")
        if gated is not None:
            hub.showStep("gated")
            for slot in (STRESS, REST):
                mode = GATED_MODE.format(slot=slot)
                try:
                    if not gated.available(mode)[0]:
                        continue
                except Exception:
                    continue
                if progress:
                    progress(f"Gated review: {gated.modeText(mode)}")
                gated.show(mode)
                gated.playButton.checked = False
                data = gated.dataOf(slot)
                if data is None:
                    continue
                frames = [(None, "")]
                if data.phases:
                    phases[slot] = data.phases[:3]
                    frames = [(data.phases[3], "end-diastole"), (data.phases[4], "end-systole")]
                _wait(GATED_CAMERA_SETTLE_MS)     # the 3D camera is placed again a moment after the layout
                with _Zoomed(slot):
                    for frame, phase in frames:
                        if frame is not None:
                            gated.showFrame(frame)
                        image = _screen()
                        if image is not None:
                            title = gated.modeText(mode) + (f" ({phase})" if phase else "")
                            screens["gated"].append((title, [image], None))
    finally:
        try:
            hub.showStep(previousStep)
        except Exception:
            logging.warning("MPI report: could not go back to the step shown before", exc_info=True)
        if previousModule and previousModule != HUB_MODULE:
            slicer.util.selectModule(previousModule)
    return screens, phases


# --- the report ---------------------------------------------------------------------------------------------------
def buildReport(path, screens, phases, comment=""):
    """The PdfReport with every section (not drawn yet)."""
    pair, titles = studyPair()
    report = rp.PdfReport(path, rp.TITLE, REPORT_BANNER_PATH)
    report.heading("Patient and study")
    report.keyValues(patientRows())
    report.paragraph(rp.DISCLAIMER, size=9, bold=True, color=rp.DISCLAIMER_COLOR)
    studies = studyRows(pair, titles)
    if studies:
        report.keepWithNext()
        report.heading("Studies")
        report.table(["Study", "Series", "Acquired", "Radiopharmaceutical", "Injected", "Gated"], studies,
                     alignRight=[False] * 6)
    results = resultRows(pair, titles, phases)
    if results:
        report.keepWithNext()
        report.heading("Results")
        report.table(["Study", "LV cavity (ml)", "Myocardium (ml)", "EDV (ml)", "ESV (ml)", "EF (%)"], results)
        tid = tidText(pair)
        if tid:
            report.paragraph(tid, size=8.5, bold=True)
        report.paragraph("LV cavity and myocardium: static study (Myocardium step). EDV, ESV and EF: gated study "
                         "(Gated Review, LV cavity volume of every frame).", size=7, italic=True)
    for key, heading in (("perfusion", "Perfusion"), ("gated", "Gated review")):
        if not screens.get(key):
            continue
        for index, (title, images, captions) in enumerate(screens[key]):
            if index == 0:
                report.keepWithNext()
                report.heading(heading)
            report.keepWithNext()
            report.paragraph(title, size=8.5, bold=True, color=rp.HEADING_COLOR)
            report.imageRow(images, captions=captions,
                            maxHeightMm=SCREEN_MAX_HEIGHT_MM if len(images) == 1 else VIEWS_MAX_HEIGHT_MM)
    if comment:
        report.keepWithNext()
        report.heading("Comment")
        report.paragraph(comment, size=9.5)
    return report


def _askOptions(title, dicom):
    """(series name or None, comment) from a small dialog; None when cancelled."""
    import qt
    slicer = _slicer()
    dialog = qt.QDialog(slicer.util.mainWindow())
    dialog.setWindowTitle(title)
    form = qt.QFormLayout(dialog)
    nameEdit = None
    if dicom:
        nameEdit = qt.QLineEdit(dicomexport.defaultSeriesName("Report"))
        nameEdit.setMinimumWidth(360)
        form.addRow("Series name:", nameEdit)
    commentEdit = qt.QPlainTextEdit()
    commentEdit.setFixedHeight(90)
    commentEdit.placeholderText = "Comment / conclusion (optional, at the end of the report)"
    form.addRow("Comment:", commentEdit)
    note = qt.QLabel("The Perfusion and Gated Review screens are shown for a moment and taken as they look.")
    note.wordWrap = True
    form.addRow(note)
    buttons = qt.QDialogButtonBox()   # buttons one by one: PythonQt takes the OR-ed flags as an orientation
    buttons.addButton("Save", qt.QDialogButtonBox.AcceptRole)
    buttons.addButton("Cancel", qt.QDialogButtonBox.RejectRole)
    buttons.connect("accepted()", dialog.accept)
    buttons.connect("rejected()", dialog.reject)
    form.addRow(buttons)
    if not dialog.exec_():
        return None
    name = None
    if nameEdit is not None:
        name = dicomexport.cleanSeriesName(nameEdit.text) or dicomexport.defaultSeriesName("Report")
    return name, commentEdit.toPlainText().strip()


def _capture():
    slicer = _slicer()
    screens, phases = captureScreens(lambda text: slicer.util.showStatusMessage(f"Report: {text}", 3000))
    if not screens["perfusion"] and not screens["gated"]:
        raise ReportError("There is nothing to report yet: the Perfusion and Gated Review steps are not ready "
                          "(reorient the studies and detect the myocardium first).")
    return screens, phases


def saveReportPdf():
    """The report as a PDF where the user picks. Returns the path or None."""
    import qt
    slicer = _slicer()
    options = _askOptions("Save report as PDF", dicom=False)
    if options is None:
        return None
    _, comment = options
    folder = qt.QSettings().value(SETTING_REPORT_FOLDER) or qt.QDir.homePath()
    path = qt.QFileDialog.getSaveFileName(
        slicer.util.mainWindow(), "Save report as PDF",
        os.path.join(folder, f"Tarvos_report_{dicomexport.caseLabel()}_{dicomexport.stamp()}.pdf"), "PDF (*.pdf)")
    if not path:
        return None
    path = str(path)
    if not path.lower().endswith(".pdf"):
        path += ".pdf"
    qt.QSettings().setValue(SETTING_REPORT_FOLDER, os.path.dirname(path))

    def save():
        screens, phases = _capture()
        with tempfile.TemporaryDirectory(dir=os.path.dirname(path)) as staging:
            scratch = os.path.join(staging, "report.pdf")
            pages = buildReport(scratch, screens, phases, comment).finish()
            os.replace(scratch, path)
        return pages
    pages = dicomexport._run("Save report as PDF", save)
    if pages is None:
        return None
    slicer.util.showStatusMessage(f"Report saved: {path} ({pages} page{'s' if pages != 1 else ''})", 6000)
    qt.QDesktopServices.openUrl(qt.QUrl.fromLocalFile(path))
    return path


def exportReport(folder, seriesName, comment=""):
    """The report pages as Secondary Capture images (one per page, one series) in the patient's study, written to
    folder and added to Castor / the DICOM database. Returns (paths, reference node or None, added)."""
    import qt
    from pydicom.uid import generate_uid
    screens, phases = _capture()
    tags, _, reference = dicomexport.exportTags()
    seriesUid = generate_uid()
    base = f"Tarvos_report_{dicomexport.caseLabel()}_{dicomexport.stamp()}"
    paths = []
    with tempfile.TemporaryDirectory() as work:
        pngs = buildReport(None, screens, phases, comment).renderImages(work)
        for number, png in enumerate(pngs, start=1):
            image = qt.QImage(png)
            dataset = dicomexport.secondaryCaptureDataset(
                dicomexport.imagePixels(image), tags, seriesUid, number, seriesName,
                f"Tarvos report, page {number} of {len(pngs)} (research use only)")
            dataset.SeriesNumber = dicomexport.REPORT_SERIES_NUMBER
            dataset.ImageType = ["DERIVED", "SECONDARY"]
            dataset.DerivationDescription = rp.TITLE
            dataset.PixelSpacing = [f"{25.4 / rp.IMAGE_DPI:.6f}"] * 2       # the A4 page in mm
            path = os.path.join(folder, f"{base}_{number:02d}.dcm")
            dicomexport.writeDataset(dataset, path)
            paths.append(path)
    added = "Castor" if dicomexport.addToCastor(paths) else all([dicomexport.addToDatabase(p) for p in paths])
    return paths, reference, added


def saveReportDicom(seriesName=None):
    """Toolbar: asks the series name and a comment, then saves the report as DICOM pages."""
    options = _askOptions("Save report as DICOM", dicom=True)
    if options is None:
        return None
    name, comment = options
    folder = dicomexport.dicomFolder()
    if not folder:
        return None
    result = dicomexport._run("Save report as DICOM", lambda: exportReport(folder, seriesName or name, comment))
    if result is not None:
        dicomexport._report("Report", *result)
    return result
