"""Small Qt helpers shared by the MPI modules."""

# ---------------------------------------------------------------------------
# Settings of this file: edit the values here. A value shown in Advanced parameters takes the one here as its
# built-in default; a value saved with Save parameters overrides it until Restore defaults.
# ---------------------------------------------------------------------------
# (normal, hover, pressed)
BUTTON_COLORS = {
    "primary": ("#2f7ed8", "#4a92e3", "#2466b3"),   # start / go to the next step
    "action": ("#e0782a", "#ea8f48", "#c2631b"),    # interactive placement
    "create": ("#2e9e5b", "#3cb46c", "#24804a"),    # produces data
}


ZERO_WIDTH_SPACE = "\u200b"


def breakable(text):
    """Text that may wrap after _ - . / : long node names without spaces would otherwise not wrap."""
    for character in "_-./":
        text = text.replace(character, character + ZERO_WIDTH_SPACE)
    return text


def narrowLabel(label):
    """A wrapped label that takes the width it is given and never widens the module panel (a long node
    name would otherwise make the panel wider than Slicer lets it be, cutting off the controls)."""
    import qt
    label.wordWrap = True
    policy = label.sizePolicy
    policy.setHorizontalPolicy(qt.QSizePolicy.Ignored)
    label.setSizePolicy(policy)
    label.setMinimumWidth(0)
    return label


# ---------------------------------------------------------------------------------------------------------------
# Panels that never get wider than the module panel
# ---------------------------------------------------------------------------------------------------------------
# The hub caps Slicer's module panel (PANEL_MAX_WIDTH). The panel is a resizable scroll area without a horizontal
# scroll bar, so content whose minimum width is larger than the panel was cut off on the right (sliders, buttons):
# a combo box asked for the width of its longest item and a label for its whole text on one line, and one long volume
# or segment name was enough. fitPanel() lets them narrow: combo boxes size themselves from a few characters and cut
# a long item with "...", labels wrap onto more lines and form rows put the field under a long label. A wrapped label
# reports a one-line minimum height, so its height at the current width is kept as its minimum (a short panel then
# scrolls instead of squeezing the text).

COMBO_MIN_CHARACTERS = 8      # a combo box shows at least this many characters, but never asks for more
COMBO_MIN_WIDTH = 60          # px
COMBO_POPUP_MAX_WIDTH = 600   # px: the open list is as wide as its longest item, up to this
LABEL_MIN_WIDTH = 120         # px: a label holding one long word (a node name) may narrow to this and cut the word
_CAPPED_LABEL = "mpiFitCappedWidth"
_BASE_MINIMUM = "mpiFitBaseMinimumHeight"
_GUARDS = []
_GUARD_CLASS = []


def _narrowCombo(combo, root):
    import qt
    if combo.sizeAdjustPolicy != qt.QComboBox.AdjustToMinimumContentsLengthWithIcon:
        combo.setSizeAdjustPolicy(qt.QComboBox.AdjustToMinimumContentsLengthWithIcon)
    if combo.minimumContentsLength <= 0:
        combo.setMinimumContentsLength(COMBO_MIN_CHARACTERS)
    policy = combo.sizePolicy
    if policy.horizontalPolicy() == qt.QSizePolicy.Preferred:
        policy.setHorizontalPolicy(qt.QSizePolicy.Expanding)
        combo.setSizePolicy(policy)
    # Qt caches the minimum size hint from the longest item and a ctkComboBox keeps asking for its current item's
    # full width: an explicit minimum width replaces both
    if combo.minimumWidth == 0:
        combo.setMinimumWidth(COMBO_MIN_WIDTH)
    if combo.inherits("ctkComboBox") and combo.elideMode == qt.Qt.ElideNone:
        combo.elideMode = qt.Qt.ElideMiddle
    view = combo.view()
    if view is not None and combo.count > 0:
        wanted = min(COMBO_POPUP_MAX_WIDTH, int(view.sizeHintForColumn(0)) + 30)
        if view.minimumWidth != wanted:
            view.setMinimumWidth(wanted)   # the open list shows the full names
    # containers that may not shrink below their preferred width (collapsible sections) would pass a wide combo on
    parent = combo.parentWidget()
    while parent is not None:
        policy = parent.sizePolicy
        if policy.horizontalPolicy() == qt.QSizePolicy.Minimum:
            policy.setHorizontalPolicy(qt.QSizePolicy.Preferred)
            parent.setSizePolicy(policy)
        if parent == root:
            break
        parent = parent.parentWidget()


def _isTextLabel(label):
    if label.objectName == "MPIBanner":
        return False
    try:
        pixmap = label.pixmap
        if pixmap is not None and not pixmap.isNull():
            return False
    except Exception:
        pass
    return True


def _baseMinimumHeight(widget):
    value = widget.property(_BASE_MINIMUM)
    if value is None:
        value = int(widget.minimumHeight)
        widget.setProperty(_BASE_MINIMUM, value)
    return int(value)


def _wrapLabel(label):
    import qt
    if not _isTextLabel(label):
        return
    if label.sizePolicy.horizontalPolicy() == qt.QSizePolicy.Ignored:
        return   # narrowLabel: already takes any width
    if not label.wordWrap:
        label.wordWrap = True
    # a wrapped label is still as wide as its longest word: a long node name without spaces may be cut instead
    capped = bool(label.property(_CAPPED_LABEL))
    longest = label.minimumSizeHint.width()
    if longest > LABEL_MIN_WIDTH and (capped or label.minimumWidth == 0):
        if label.minimumWidth != LABEL_MIN_WIDTH:
            label.setMinimumWidth(LABEL_MIN_WIDTH)
        label.setProperty(_CAPPED_LABEL, True)
    elif capped:
        label.setMinimumWidth(0)
        label.setProperty(_CAPPED_LABEL, False)
    # its height at the current width as minimum, so a short panel does not squeeze the lines together
    if not label.isVisible() or label.width < 30:
        return
    if label.maximumHeight == label.minimumHeight and label.property(_BASE_MINIMUM) is None:
        return   # fixed height set by the module
    height = label.heightForWidth(label.width)
    if height <= 0:
        height = label.sizeHint.height()
    wanted = max(_baseMinimumHeight(label), int(height))
    if label.minimumHeight != wanted:
        label.setMinimumHeight(wanted)


def _fitOnce(root):
    import qt
    for combo in root.findChildren("QComboBox"):
        try:
            _narrowCombo(combo, root)
        except Exception:
            pass
    for label in root.findChildren("QLabel"):
        try:
            _wrapLabel(label)
        except Exception:
            pass
    for form in root.findChildren("QFormLayout"):
        try:
            if form.rowWrapPolicy == qt.QFormLayout.DontWrapRows:
                form.setRowWrapPolicy(qt.QFormLayout.WrapLongRows)
        except Exception:
            pass


def _guardClass():
    """The event filter class, made on first use (qt is only importable inside Slicer)."""
    if not _GUARD_CLASS:
        import qt

        class PanelGuard(qt.QObject):
            """Fits the panel again shortly after it is resized or shown (fast) or re-laid out: rows added, a section
            expanded, a text changed (slow, so a running cine that updates labels costs little)."""

            FAST_MS = 60
            SLOW_MS = 400

            def __init__(self, root):
                qt.QObject.__init__(self)
                self.root = root
                self.timer = qt.QTimer()
                self.timer.setSingleShot(True)
                self.timer.connect("timeout()", self.apply)

            def eventFilter(self, obj, event):
                try:
                    kind = event.type()
                    if kind in (qt.QEvent.Resize, qt.QEvent.Show):
                        if not self.timer.isActive() or self.timer.interval > self.FAST_MS:
                            self.timer.setInterval(self.FAST_MS)
                            self.timer.start()
                    elif kind == qt.QEvent.LayoutRequest and not self.timer.isActive():
                        self.timer.setInterval(self.SLOW_MS)
                        self.timer.start()
                except Exception:
                    pass
                return False

            def apply(self):
                try:
                    if self.root.isVisible():
                        _fitOnce(self.root)
                except Exception:
                    pass   # the panel was deleted (module reloaded)

        _GUARD_CLASS.append(PanelGuard)
    return _GUARD_CLASS[0]


def fitPanel(root):
    """Never wider than the module panel: combo boxes below root elide long items with "...", labels wrap, long form
    rows wrap (see above). Called by the hub for every page it shows; re-applied automatically while the page is used
    (new rows, changed texts). Safe to call repeatedly."""
    if root is None:
        return
    guard = None
    for existing in list(_GUARDS):
        try:
            if existing.root == root:
                guard = existing
                break
        except Exception:
            _GUARDS.remove(existing)   # its panel was deleted
    if guard is None:
        guard = _guardClass()(root)
        root.installEventFilter(guard)
        _GUARDS.append(guard)
    _fitOnce(root)


def styleButton(button, kind="primary"):
    """Coloured main action button (white bold text, grey when disabled)."""
    normal, hover, pressed = BUTTON_COLORS[kind]
    button.setStyleSheet(
        f"QPushButton {{ background-color: {normal}; color: white; font-weight: bold; border: none;"
        f" border-radius: 4px; padding: 6px 12px; }}"
        f"QPushButton:hover {{ background-color: {hover}; }}"
        f"QPushButton:pressed {{ background-color: {pressed}; }}"
        "QPushButton:disabled { background-color: #9aa1a7; color: #eceff1; }")
    button.setMinimumHeight(30)
    return button


class StudyPairSelector:
    """Study 1 (stress) and Study 2 (rest) of the two-study screens, chosen from the studies of the
    scene (role None left out). Filled from the roles at first; a pick here is shared by all steps
    (session.stressRestStudies). Call refresh() when the step is entered and cleanup() at the end."""

    LABELS = {"stress": "Study 1 (stress):", "rest": "Study 2 (rest):"}

    def __init__(self, parentLayout):
        import ctk
        import qt
        from MyocardialPerfusionImagingLib import session
        self.session = session
        self._filling = False
        self._ids = []
        self.widget = qt.QFrame()
        form = qt.QFormLayout(self.widget)
        form.setContentsMargins(0, 0, 0, 0)
        self.combos = {}
        for slot in session.STUDY_SLOTS:
            combo = ctk.ctkComboBox()   # a long volume name is elided with ... (fitPanel)
            combo.setSizeAdjustPolicy(qt.QComboBox.AdjustToMinimumContentsLengthWithIcon)
            combo.setMinimumContentsLength(12)
            combo.toolTip = ("Volume shown as the stress study (top / first)" if slot == "stress"
                             else "Volume shown as the rest study (bottom / second)")
            combo.connect("activated(int)", lambda index, s=slot: self.onActivated(s, index))
            self.combos[slot] = combo
            row = qt.QHBoxLayout()
            row.addWidget(combo, 1)
            if slot == "stress":
                swap = qt.QPushButton("⇅")
                swap.toolTip = "Swap Study 1 and Study 2"
                swap.setMaximumWidth(32)
                swap.connect("clicked(bool)", lambda _: self.onSwap())
                row.addWidget(swap)
            else:
                reset = qt.QPushButton("By role")
                reset.toolTip = "Pick Study 1 and Study 2 from the roles set in Data roles again"
                reset.connect("clicked(bool)", lambda _: session.resetStudyPair())
                row.addWidget(reset)
            form.addRow(self.LABELS[slot], row)
        parentLayout.addWidget(self.widget)
        session.addListener(self.refresh)
        self.refresh()

    def refresh(self):
        try:
            candidates = self.session.candidateStudies()
            pair = self.session.stressRestStudies()
        except Exception:
            return
        from MyocardialPerfusionImagingLib import studies as studiesLib
        self._filling = True
        try:
            self._ids = [""] + [n.GetID() for n in candidates]
            for slot, combo in self.combos.items():
                combo.clear()
                combo.addItem("(none)")
                for node in candidates:
                    role, _ = studiesLib.studyRole(node)   # a guessed role reads like a confirmed one
                    combo.addItem(f"{role} · {node.GetName()}")
                current = pair.get(slot)
                combo.setCurrentIndex(self._ids.index(current.GetID()) if current is not None
                                      and current.GetID() in self._ids else 0)
        finally:
            self._filling = False

    def onActivated(self, slot, index):
        if self._filling or not (0 <= index < len(self._ids)):
            return
        import slicer
        node = slicer.mrmlScene.GetNodeByID(self._ids[index]) if self._ids[index] else None
        self.session.setStudySlot(slot, node)

    def onSwap(self):
        pair = self.session.stressRestStudies()
        self.session.setStudyPair(pair["rest"], pair["stress"])

    def cleanup(self):
        self.session.removeListener(self.refresh)
