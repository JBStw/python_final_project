# /// script
# requires-python = ">=3.10,<3.14"
# dependencies = ["PyQt5>=5.15.10,<5.16", "pandas>=2.0", "joblib>=1.3", "scikit-learn>=1.8,<1.11"]
# ///
"""課堂展示專用。放在 machine_learning 下，以 uv run --python 3.12 demo_gui.py 啟動。
模型與測試集均從專案讀取，匯出僅使用 output_data/demo。
"""
import csv
import hashlib
import json
import os
import re
import sys
import unicodedata
from pathlib import Path

BASE = Path(__file__).resolve().parent
MODEL = BASE / "model" / "label_model.joblib"
DATASETS = {
    "40": ("原始測試集", BASE / "A2_message_data" / "test_labeled.csv"),
    "60": ("示範測試集", BASE / "demo_data" / "demo_test_labeled.csv"),
}
OUTPUT = BASE.parent / "output_data" / "demo"
LABELS = {"urgent": "緊急", "normal": "一般", "low": "低優先"}
COLUMNS = ["sender", "message", "label", "predicted_label", "confidence", "correct"]


def normalize_text(value, lower=False):
    # 沿用 train.py / predict.py 的文字前處理。
    s = unicodedata.normalize("NFKC", str(value))
    s = re.sub(r"\s+", " ", s).strip()
    return s.lower() if lower else s


def evaluate_demo(dataset):
    """只將寄件者與內容交給模型，取得結果後再比對人工標註。"""
    import joblib
    import pandas as pd
    import sklearn

    _, path = DATASETS[dataset]
    for f in (MODEL, path):
        if not f.is_file():
            raise FileNotFoundError(f"找不到 {f}。請確認 demo_gui.py 放在專案的 machine_learning 資料夾內。")
    data = pd.read_csv(path, dtype=str, encoding="utf-8-sig").fillna("")
    required = COLUMNS[:3]
    if not set(required).issubset(data.columns):
        raise ValueError("測試集需要 sender、message、label 欄位。")
    data = data[required].copy()
    data["label"] = data["label"].map(lambda s: normalize_text(s, lower=True))
    if data.empty or not data["label"].isin(LABELS).all():
        raise ValueError("測試集為空或含有無效標籤。")
    if len(data) != int(dataset):
        raise ValueError(f"測試集實際有 {len(data)} 筆，預期為 {dataset} 筆。")
    features = pd.DataFrame({
        "sender": data["sender"].map(lambda s: normalize_text(s, lower=True)),
        "message": data["message"].map(normalize_text),
    })
    if (features["message"] == "").any():
        raise ValueError("測試集中有空白訊息。")
    bundle = joblib.load(MODEL)
    clf = bundle["model"]
    X = bundle["vectorizer"].transform(features)
    data["predicted_label"] = clf.predict(X)
    prob = clf.predict_proba(X)
    if set(clf.classes_) != set(LABELS) or not data["predicted_label"].isin(LABELS).all():
        raise ValueError("目前的模型無法提供緊急、一般、低優先三種分類。")
    data["confidence"] = prob.max(axis=1).round(4)
    data["correct"] = data["label"] == data["predicted_label"]
    rows = data.to_dict("records")
    for i, row in enumerate(rows):
        row["id"] = i
        # 依模型的 classes_ 對照三欄，避免把機率畫在錯誤類別上。
        row["prob"] = {str(c): float(p) for c, p in zip(clf.classes_, prob[i])}

    # 使用 train.py 相同的索引，檢查是否有訓練資料重複出現在測試集中。
    registry = bundle.get("registry")
    overlap = None
    if registry is not None:
        overlap = sum(
            hashlib.sha1(f"{s}\x1f{m}".encode("utf-8")).hexdigest() in registry
            for s, m in zip(features["sender"], features["message"])
        )
    return {"rows": rows, "overlap": overlap, "version": sklearn.__version__,
            "trained": bundle.get("meta", {}).get("sklearn_version", "")}


# 在背景程序跑模型，載入套件時仍可移動、縮放或關閉視窗。
if __name__ == "__main__" and sys.argv[1:2] == ["--predict"]:
    try:
        result = evaluate_demo(sys.argv[2])
    except Exception as exc:
        result = {"error": str(exc) or type(exc).__name__}
    sys.stdout.buffer.write(json.dumps(result, ensure_ascii=False, allow_nan=False).encode("utf-8"))
    sys.exit(0)


try:
    from PyQt5.QtCore import (Qt, QSize, QRect, QRectF, QPointF, QTimer, QProcess,
                              QModelIndex, QAbstractTableModel, pyqtSignal)
    from PyQt5.QtGui import (QColor, QPalette, QFont, QFontMetrics, QPainter, QPen,
                             QPixmap, QIcon, QPainterPath, QKeySequence, QLinearGradient)
    from PyQt5.QtWidgets import (
        QApplication, QWidget, QFrame, QLabel, QHBoxLayout, QVBoxLayout, QPushButton,
        QLineEdit, QHeaderView, QTableView, QAbstractItemView, QStyledItemDelegate,
        QStyle, QToolTip, QShortcut, QStackedWidget, QTextEdit, QMessageBox, QSizePolicy,
    )
except ImportError:
    raise SystemExit("請使用 uv run --python 3.12 demo_gui.py 啟動，以載入 PyQt5。")


INK = "#172439"
MUTED = "#64748B"
BLUE = "#2859DD"
BORDER = "#E1E7EF"
DIM = "#96A4B9"
GREEN = "#07876B"
RED = "#D44B55"
# 文字、圖表、底色
TONES = {
    "urgent": ("#C93C4B", "#F56C74", "#FFEBEE"),
    "normal": ("#2557CA", "#5383EA", "#EAF1FF"),
    "low": ("#087C6A", "#24B89B", "#DFF7F0"),
}
AVATARS = [
    ("#E3ECFF", "#3457AE"), ("#DFF5ED", "#14725E"), ("#FFEBD7", "#A95620"),
    ("#FCE4EB", "#B34266"), ("#DBF2FB", "#1E6F98"), ("#EBE7FF", "#6653B6"),
]


def font(size, weight=400):
    f = QFont()
    if os.name == "nt":
        f.setFamilies(["Segoe UI", "Microsoft JhengHei UI", "Microsoft JhengHei"])
    elif sys.platform == "darwin":
        f.setFamilies(["Helvetica Neue", "PingFang TC"])
    else:
        f.setFamilies(["Inter", "Noto Sans CJK TC"])
    f.setPixelSize(size)
    f.setWeight({400: QFont.Normal, 500: QFont.Medium, 600: QFont.DemiBold,
                 700: QFont.Bold, 800: QFont.ExtraBold}[weight])
    return f


def box(p, x, y, w, h, fill, r=6, border=None):
    p.setPen(QPen(QColor(border), 1) if border else Qt.NoPen)
    p.setBrush(QColor(fill))
    p.drawRoundedRect(QRectF(x, y, w, h), r, r)


def text(p, rect, s, size=14, color=INK, weight=400, align=Qt.AlignLeft, elide=False):
    p.setFont(font(size, weight))
    p.setPen(QColor(color))
    if elide:
        s = p.fontMetrics().elidedText(s, Qt.ElideRight, max(0, int(rect.width())))
    p.drawText(rect, int(Qt.AlignVCenter | align | Qt.TextSingleLine), s)


def line(p, x1, y1, x2, y2, color=BORDER, width=1):
    p.setPen(QPen(QColor(color), width, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
    p.drawLine(QPointF(x1, y1), QPointF(x2, y2))


def symbol(p, name, x, y, size, color=INK):
    """在 24 × 24 座標上繪製介面圖示，可隨 Windows 縮放。"""
    p.save()
    p.translate(x, y)
    p.scale(size / 24, size / 24)
    p.setRenderHint(QPainter.Antialiasing)
    p.setPen(QPen(QColor(color), 2.1, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
    p.setBrush(Qt.NoBrush)

    def stroke(*pts):
        path = QPainterPath(QPointF(*pts[0]))
        for point in pts[1:]:
            path.lineTo(*point)
        p.drawPath(path)

    if name == "logo":
        g = QLinearGradient(3, 0, 21, 24)
        g.setColorAt(0, QColor("#5284FF"))
        g.setColorAt(1, QColor("#2148CA"))
        p.setBrush(g)
        p.setPen(Qt.NoPen)
        p.drawRoundedRect(QRectF(0, 0, 24, 24), 6.5, 6.5)
        box(p, 4.1, 6.0, 15.8, 12.0, "#FFFFFF", 2.25)
        p.setPen(QPen(QColor("#3864E6"), 1.6, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
        p.setBrush(Qt.NoBrush)
        stroke((4.5, 7.6), (12, 13.0), (19.5, 7.6))
    elif name == "search":
        p.drawEllipse(QRectF(3, 3, 13.5, 13.5))
        stroke((15, 15), (21, 21))
    elif name == "export":
        stroke((12, 3), (12, 15))
        stroke((7.5, 11), (12, 15.5), (16.5, 11))
        stroke((4, 15), (4, 20), (20, 20), (20, 15))
    elif name == "expand":
        for i, j in [(1, 1), (1, -1), (-1, 1), (-1, -1)]:
            stroke((12+4*i, 12+9*j), (12+9*i, 12+9*j), (12+9*i, 12+4*j))
    elif name == "collapse":
        for i, j in [(1, 1), (1, -1), (-1, 1), (-1, -1)]:
            stroke((12+9*i, 12+4*j), (12+4*i, 12+4*j), (12+4*i, 12+9*j))
    elif name == "check":
        stroke((5, 12.5), (9.5, 17), (19, 7))
    elif name == "cross":
        stroke((6, 6), (18, 18))
        stroke((6, 18), (18, 6))
    elif name == "right":
        stroke((9, 5), (16, 12), (9, 19))
    elif name == "left":
        stroke((15, 5), (8, 12), (15, 19))
    elif name == "arrow":
        stroke((4, 12), (20, 12))
        stroke((14, 6), (20, 12), (14, 18))
    elif name == "urgent":
        for t in (4, 12):
            stroke((5, t+6), (12, t), (19, t+6))
    elif name == "normal":
        stroke((5, 9), (19, 9))
        stroke((5, 15), (19, 15))
    elif name == "low":
        for t in (5, 13):
            stroke((5, t), (12, t+6), (19, t))
    elif name == "target":
        p.drawEllipse(QRectF(3, 3, 18, 18))
        p.drawEllipse(QRectF(7.4, 7.4, 9.2, 9.2))
        p.drawPoint(QPointF(12, 12))
    elif name == "sort":
        stroke((7, 9), (12, 4), (17, 9))
        stroke((7, 15), (12, 20), (17, 15))
    elif name in ("up", "down"):
        if name == "up":
            stroke((5, 15), (12, 8), (19, 15))
        else:
            stroke((5, 9), (12, 16), (19, 9))
    p.restore()


def icon(name, size=18, color=MUTED):
    pm = QPixmap(size * 3, size * 3)
    pm.fill(Qt.transparent)
    p = QPainter(pm)
    symbol(p, name, 0, 0, size * 3, color)
    p.end()
    pm.setDevicePixelRatio(3)
    return QIcon(pm)


def avatar(p, x, y, size, row):
    name = row["sender"].strip() or "?"
    bg, fg = AVATARS[row["id"] % len(AVATARS)]
    box(p, x, y, size, size, bg, size/2)
    text(p, QRectF(x, y, size, size), name[0].upper(), size//2-1, fg, 600, Qt.AlignCenter)


def pill(p, x, y, label):
    fg, _, bg = TONES[label]
    wide = len(LABELS[label]) == 3
    w = 83 if wide else 70
    box(p, x, y, w, 27, bg, 7)
    symbol(p, label, x+10, y+6, 15, fg)
    text(p, QRectF(x+29, y, w-29, 27), LABELS[label], 13, fg, 600)


def button(title, role, action, name=None, tip="", height=38):
    b = QPushButton(title)
    b.setObjectName(role)
    b.setFixedHeight(height)
    b.setCursor(Qt.PointingHandCursor)
    if name:
        b.setIcon(icon(name, 18, "white" if role == "primary" else MUTED))
        b.setIconSize(QSize(18, 18))
    if tip:
        b.setToolTip(tip)
        b.setAccessibleName(tip)
    b.clicked.connect(action)
    return b


def label(s, size=14, weight=400, color=INK):
    l = QLabel(s)
    l.setFont(font(size, weight))
    l.setStyleSheet(f"color: {color}; background: transparent;")
    return l


def layout(widget, direction="v", margins=(0, 0, 0, 0), spacing=0):
    result = (QHBoxLayout if direction == "h" else QVBoxLayout)(widget)
    result.setContentsMargins(*margins)
    result.setSpacing(spacing)
    return result


def separator():
    f = QFrame()
    f.setStyleSheet("background: #E9EDF4; border: none;")
    f.setFixedHeight(1)
    return f


class Overview(QWidget):
    """上方統計永遠以整份測試集計算。每個方格對應原始順序的一筆。"""
    chosen = pyqtSignal(int)

    def __init__(self):
        super().__init__()
        self.rows = []
        self.cells = []
        self.active = None
        self.hover = None
        self.setMouseTracking(True)
        self.setAccessibleName("測試集準確率、逐筆比對與預測分布")

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        w, h = self.width(), self.height()
        box(p, .5, .5, w-1, h-1, "white", 16, BORDER)
        self.cells.clear()
        if not self.rows:
            text(p, self.rect(), "尚未取得預測結果", 15, MUTED, align=Qt.AlignCenter)
            return
        n = len(self.rows)
        good = sum(r["correct"] for r in self.rows)
        pad = 26 if w > 1120 else 18
        a, b = int(w*.26), int(w*.64)
        for x in (a, b):
            line(p, x, 23, x, h-23)
        # 正確率環，每一筆資料佔相同的角度。
        d = min(h-40, 88, a-144)
        left = max(pad, (a-d-124)//2)
        rect = QRectF(left, (h-d)/2, d, d)
        p.setBrush(Qt.NoBrush)
        for fraction, color in [(1, "#E9EEFF"), (good/n, BLUE)]:
            p.setPen(QPen(QColor(color), 9, Qt.SolidLine, Qt.RoundCap))
            p.drawArc(rect, 90*16, -round(fraction*360*16))
        symbol(p, "target", rect.center().x()-15, h/2-15, 30, BLUE)
        x = left+d+22
        text(p, QRectF(x, h/2-34, a-x, 24), "整體準確率", 14, MUTED, 600)
        text(p, QRectF(x-1, h/2-11, a-x, 50), f"{good/n:.1%}", 36 if a>=268 else 30, INK, 700)
        # 比對矩陣
        x, end = a+pad, b-pad
        y = h/2-44
        text(p, QRectF(x, y, 92, 23), "逐筆比對", 15, INK, 600)
        ok, bad = "#4878ED", "#F08178"
        for dx, name, value, color in [(end-158, "正確", good, ok), (end-72, "誤判", n-good, bad)]:
            box(p, dx, y+7, 9, 9, color, 3)
            text(p, QRectF(dx+15, y, 62, 23), f"{name} {value}", 13, MUTED, 600)
        gap = 4 if w > 1130 else 3
        cw = (end-x-19*gap)/20
        lines = n//20
        ch = min(21, (h/2-13-(lines-1)*gap)/lines)
        top = h/2+13 - (ch*lines+(lines-1)*gap)/2
        for i, row in enumerate(self.rows):
            cell = QRectF(x+(i%20)*(cw+gap), top+(i//20)*(ch+gap), cw, ch)
            self.cells.append(cell)
            box(p, cell.x(), cell.y(), cw, ch, ok if row["correct"] else bad, 3.2)
            if self.active == i or self.hover == i:
                p.setPen(QPen(QColor(INK if self.active == i else "#557BCE"), 1.6))
                p.setBrush(Qt.NoBrush)
                p.drawRoundedRect(cell.adjusted(-1.5, -1.5, 1.5, 1.5), 4, 4)
        # 三類模型預測分布
        x, span = b+pad, w-b-2*pad
        text(p, QRectF(x, y, span, 23), "預測分布", 15, INK, 600)
        text(p, QRectF(x, y, span, 23), f"共 {n} 筆", 13, MUTED, 500, Qt.AlignRight)
        counts = {k: sum(r["predicted_label"] == k for r in self.rows) for k in LABELS}
        start = x
        for i, key in enumerate(LABELS):
            length = (span-(sum(v>0 for v in counts.values())-1)*4)*counts[key]/n
            color = TONES[key][1]
            if length:
                box(p, start, h/2-5, length, 12, color, 4)
                start += length+4
            px = x + (span-85)*i/2
            box(p, px, h/2+26, 9, 9, color, 4.5)
            text(p, QRectF(px+15, h/2+18, 86, 24), f"{LABELS[key]}  {counts[key]}",
                 13, MUTED, 600)
        p.end()

    def pick(self, pos):
        return next((i for i, r in enumerate(self.cells) if r.contains(QPointF(pos))), None)

    def mouseMoveEvent(self, event):
        i = self.pick(event.pos())
        if i == self.hover:
            return
        self.hover = i
        self.setCursor(Qt.PointingHandCursor if i is not None else Qt.ArrowCursor)
        if i is None:
            QToolTip.hideText()
        else:
            row = self.rows[i]
            result = "正確" if row["correct"] else "誤判"
            QToolTip.showText(event.globalPos(), f"第 {i+1} 筆　{row['sender']}　{result}", self)
        self.update()

    def leaveEvent(self, event):
        self.hover = None
        self.update()

    def mousePressEvent(self, event):
        i = self.pick(event.pos())
        if i is not None and event.button() == Qt.LeftButton:
            self.chosen.emit(i)


class RowModel(QAbstractTableModel):
    titles = ["寄件者與訊息", "模型預測", "信心分數", "人工標註", "比對"]
    fields = ["sender", "predicted_label", "confidence", "label", "correct"]

    def __init__(self):
        super().__init__()
        self.rows = []

    def reset_rows(self, rows):
        self.beginResetModel()
        self.rows = rows
        self.endResetModel()

    def rowCount(self, parent=QModelIndex()):
        return 0 if parent.isValid() else len(self.rows)

    def columnCount(self, parent=QModelIndex()):
        return len(self.titles)

    def headerData(self, section, orientation, role=Qt.DisplayRole):
        if role == Qt.DisplayRole and orientation == Qt.Horizontal:
            return self.titles[section]

    def data(self, index, role=Qt.DisplayRole):
        if not index.isValid() or role not in (Qt.DisplayRole, Qt.ToolTipRole, Qt.AccessibleTextRole):
            return None
        row = self.rows[index.row()]
        return (row["sender"] + "　" + row["message"], LABELS[row["predicted_label"]],
                f"{row['confidence']:.1%}", LABELS[row["label"]],
                "正確" if row["correct"] else "誤判")[index.column()]


class TableHeader(QHeaderView):
    sortRequested = pyqtSignal(str)

    def __init__(self, table):
        super().__init__(Qt.Horizontal, table)
        self.setFixedHeight(41)
        self.setSectionResizeMode(QHeaderView.Fixed)
        self.setHighlightSections(False)
        self.setMinimumSectionSize(50)
        self.setCursor(Qt.PointingHandCursor)
        self.sort_key, self.reverse = None, False

    def paintSection(self, p, rect, section):
        p.save()
        p.setRenderHint(QPainter.Antialiasing)
        p.fillRect(rect, QColor("#F7F9FC"))
        if section == 0:
            items = [("sender", "寄件者", 18), ("message", "訊息內容", 90)]
        else:
            name = RowModel.titles[section]
            left = rect.x()+(rect.width()-len(name)*13-17)/2
            items = [(RowModel.fields[section], name, left)]
        for key, name, left in items:
            selected = key == self.sort_key
            color = BLUE if selected else MUTED
            text(p, QRectF(left, 0, 70, rect.height()), name, 13, color, 600)
            arrow = ("down" if self.reverse else "up") if selected else "sort"
            symbol(p, arrow, left+len(name)*13+3, (rect.height()-14)/2, 14,
                   BLUE if selected else DIM)
        p.restore()

    def mousePressEvent(self, event):
        section = self.logicalIndexAt(event.pos())
        if event.button() == Qt.LeftButton and section >= 0:
            key = RowModel.fields[section]
            if section == 0 and event.x() > 81:
                key = "message"
            self.sortRequested.emit(key)


class RowPainter(QStyledItemDelegate):
    def paint(self, p, option, index):
        p.save()
        p.setRenderHint(QPainter.Antialiasing)
        rect = option.rect
        p.setClipRect(rect)
        x, y, w, h = rect.x(), rect.y(), rect.width(), rect.height()
        cx, cy = x+w/2, y+h/2
        section = index.column()
        row = index.model().rows[index.row()]
        active = option.state & QStyle.State_Selected
        hover = option.state & QStyle.State_MouseOver
        p.fillRect(rect, QColor("#ECF2FF" if active else "#F7FAFF" if hover else "#FFFFFF"))
        line(p, x, y+h-.5, x+w, y+h-.5, "#EDF0F5")
        if section == 0:
            if active:
                box(p, 0, y+2, 3.5, h-4, BLUE, 1.5)
            avatar(p, x+16, cy-18, 36, row)
            text(p, QRectF(x+64, cy-23, w-70, 22), row["sender"] or "未知寄件者",
                 15, INK, 600, elide=True)
            text(p, QRectF(x+64, cy+1, w-70, 22), " ".join(row["message"].split()),
                 13, MUTED, elide=True)
        elif section == 1:
            key = row["predicted_label"]
            pill(p, cx-(41.5 if key=="low" else 35), cy-13.5, key)
        elif section == 2:
            conf = row["confidence"]
            text(p, QRectF(x, cy-17, w, 22), f"{conf:.1%}", 14, INK, 600, Qt.AlignCenter)
            box(p, cx-29, cy+9, 58, 4, "#E3EAF5", 2)
            box(p, cx-29, cy+9, 58*conf, 4, "#658BED", 2)
        elif section == 3:
            text(p, rect, LABELS[row["label"]], 14, "#42516A", 500, Qt.AlignCenter)
        else:
            ok = row["correct"]
            box(p, cx-11, cy-11, 22, 22, "#DCF6ED" if ok else "#FFE5E6", 11)
            symbol(p, "check" if ok else "cross", cx-8, cy-8, 16, GREEN if ok else RED)
        p.restore()


class Identity(QWidget):
    """目前訊息的寄件者及比對結果。"""
    def __init__(self):
        super().__init__()
        self.row = None
        self.setFixedHeight(50)

    def paintEvent(self, event):
        if not self.row:
            return
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        avatar(p, 0, 5, 40, self.row)
        text(p, QRectF(52, 0, self.width()-150, 50), self.row["sender"] or "未知寄件者",
             18, INK, 700, elide=True)
        ok = self.row["correct"]
        x = self.width()-89
        box(p, x, 11, 89, 28, "#E3F8F1" if ok else "#FFEDEE", 14)
        color = GREEN if ok else RED
        symbol(p, "check" if ok else "cross", x+8, 17, 16, color)
        text(p, QRectF(x+28, 11, 59, 28), "預測正確" if ok else "預測錯誤", 13, color, 600)


class Comparison(QWidget):
    def __init__(self):
        super().__init__()
        self.row = None
        self.setFixedHeight(83)

    def paintEvent(self, event):
        if not self.row:
            return
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        w, h = self.width(), self.height()
        box(p, 0, 0, w, h, "#F7F9FC", 12)
        line(p, w/2, 16, w/2, h-16)
        for i, (key, title) in enumerate([("predicted_label", "模型預測"), ("label", "人工標註")]):
            x = i*w/2
            text(p, QRectF(x, max(3, (h-55)*.32), w/2, 23), title, 13, MUTED, 500, Qt.AlignCenter)
            data = self.row[key]
            pill(p, x+w/4-(41.5 if data=="low" else 35), h*.51-2, data)


class Probabilities(QWidget):
    def __init__(self):
        super().__init__()
        self.row = None
        self.setFixedHeight(150)

    def paintEvent(self, event):
        if not self.row:
            return
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        w, h = self.width(), self.height()
        text(p, QRectF(0, 0, w, 27), "各類別預測機率", 15, INK, 600)
        for i, key in enumerate(LABELS):
            value = self.row["prob"][key]
            cy = (h-31)/3*(i+.5)+31
            text(p, QRectF(0, cy-11, 56, 22), LABELS[key], 14, "#455471", 500)
            box(p, 59, cy-4, w-127, 8, "#EAF0F6", 4)
            if value > 0:
                box(p, 59, cy-4, (w-127)*value, 8, TONES[key][1], 4)
            text(p, QRectF(w-65, cy-11, 65, 22), f"{value:.1%}", 14, INK, 600, Qt.AlignRight)


class Detail(QFrame):
    def __init__(self, previous, following, next_error):
        super().__init__()
        self.setObjectName("panel")
        outer = layout(self)
        top = layout(None, "h", (20, 0, 16, 0), 5)
        title = label("訊息詳情", 17, 700)
        title.setFixedHeight(64)
        top.addWidget(title)
        top.addStretch()
        self.index = label("", 13, 500, MUTED)
        top.addWidget(self.index)
        top.addSpacing(5)
        self.prev = button("", "nav", previous, "left", "上一筆", 30)
        self.next = button("", "nav", following, "right", "下一筆", 30)
        for b in (self.prev, self.next):
            b.setFixedWidth(30)
            top.addWidget(b)
        outer.addLayout(top)
        outer.addWidget(separator())
        self.stack = QStackedWidget()
        empty = label("請選擇一筆訊息", 14, 500, MUTED)
        empty.setAlignment(Qt.AlignCenter)
        self.stack.addWidget(empty)

        content = QWidget()
        body = layout(content, "v", (21, 13, 21, 19), 10)
        self.identity = Identity()
        body.addWidget(self.identity)
        self.message = QTextEdit()
        self.message.setReadOnly(True)
        self.message.setFrameShape(QFrame.NoFrame)
        self.message.setFont(font(16))
        self.message.setMinimumHeight(46)
        self.message.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.message.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Expanding)
        self.message.document().setDocumentMargin(0)
        self.message.setAccessibleName("完整訊息")
        body.addWidget(self.message, 1)
        self.compare = Comparison()
        self.probs = Probabilities()
        body.addWidget(self.compare)
        body.addWidget(self.probs)
        self.next_bad = button("下一筆誤判", "secondary", next_error, tip="跳至下一筆誤判，必要時清除篩選", height=40)
        self.next_bad.setIcon(icon("arrow", 16, BLUE))
        self.next_bad.setLayoutDirection(Qt.RightToLeft)
        body.addWidget(self.next_bad)
        self.stack.addWidget(content)
        outer.addWidget(self.stack, 1)
        self.body = body
        self.title = title
        self.set_record(None, 0, 0)

    def compact(self, mode, small):
        self.title.setFixedHeight(45 if small else 54 if mode else 64)
        pad = 16 if mode else 21
        self.body.setContentsMargins(pad, 4 if small else 7 if mode else 13,
                                     pad, 8 if small else 12 if mode else 19)
        self.body.setSpacing(4 if small else 6 if mode else 10)
        self.identity.setFixedHeight(46 if small else 50)
        self.compare.setFixedHeight(63 if small else 71 if mode else 83)
        self.probs.setFixedHeight(103 if small else 116 if mode else 150)
        self.next_bad.setFixedHeight(33 if small else 34 if mode else 40)

    def set_record(self, row, pos, total):
        self.stack.setCurrentIndex(1 if row else 0)
        self.index.setText(f"{pos+1} / {total}" if row else "")
        self.prev.setEnabled(bool(row) and pos > 0)
        self.next.setEnabled(bool(row) and pos < total-1)
        if row is None:
            return
        self.identity.setToolTip(row["sender"])
        for component in (self.identity, self.compare, self.probs):
            component.row = row
            component.update()
        self.message.setPlainText(row["message"])
        cursor = self.message.textCursor()
        cursor.select(cursor.Document)
        fmt = cursor.blockFormat()
        fmt.setLineHeight(122, 1)
        cursor.setBlockFormat(fmt)
        cursor.clearSelection()
        cursor.setPosition(0)
        self.message.setTextCursor(cursor)
        self.message.verticalScrollBar().setValue(0)


STYLE = """
QWidget { color: #172439; outline: none; }
QWidget#window { background: #F3F6FB; }
QFrame#header { background: white; border: none; border-bottom: 1px solid #E2E8F1; }
QFrame#panel { background: white; border: 1px solid #E1E7EF; border-radius: 15px; }
QFrame#switch { background: #EEF2F8; border-radius: 10px; }
QPushButton { background: transparent; border: 1px solid transparent; border-radius: 8px;
              padding: 0 12px; font-size: 14px; font-weight: 600; color: #5A6980; }
QPushButton:hover { background: #E1E9F5; color: #1F4CC7; }
QPushButton:focus { border: 1px solid #7899F2; }
QPushButton:checked { color: #214CD0; background: white; border: 1px solid #D9E1EE; }
QPushButton#primary { background: #2859DD; color: white; padding: 0 16px; }
QPushButton#primary:hover { background: #1946C6; }
QPushButton#primary:pressed { background: #173C9E; }
QPushButton#primary:disabled { background: #B2C2E5; color: white; }
QPushButton#secondary { background: #EEF3FF; color: #2552D3; border: 1px solid #DBE6FF; }
QPushButton#secondary:hover { background: #DCE7FF; }
QPushButton#secondary:pressed { background: #CEDFFF; }
QPushButton#nav { border: 1px solid #DEE5EF; background: white; padding: 0; }
QPushButton#nav:hover { background: #F1F5FF; border-color: #B5C8F1; }
QPushButton#nav:pressed { background: #E3EDFE; }
QPushButton#tab { border-radius: 0; padding: 0 5px; border: none; border-bottom: 3px solid transparent; }
QPushButton#tab:hover { background: #F7F9FF; }
QPushButton#tab:checked { background: transparent; color: #2859DD; border-bottom: 3px solid #2859DD; }
QPushButton#tab:focus { background: #F4F7FF; }
QPushButton#errors { border: 1px solid #DEE5EF; padding: 0 10px; font-size: 13px; }
QPushButton#errors:hover { background: #FFF5F4; color: #C9434E; }
QPushButton#errors:checked { color: #C93C4B; background: #FFF1EF; border-color: #F5BBB8; }
QPushButton:disabled { color: #9DADBF; }
QLineEdit { border: 1px solid #DEE5EF; border-radius: 8px; padding: 0 5px; background: #FBFCFF; font-size: 13px; }
QLineEdit:focus { background: white; border-color: #6384E2; }
QTextEdit { background: transparent; border: none; color: #34435D; selection-background-color: #D2E3FF; selection-color: #152A47; }
QTableView { background: white; border: none; selection-background-color: #ECF2FF; }
QHeaderView, QHeaderView::section { background: #F7F9FC; border: none; }
QScrollBar:vertical { width: 8px; margin: 0; border: none; background: #F9FBFD; }
QScrollBar::handle:vertical { background: #C3CFDF; border-radius: 4px; min-height: 30px; }
QScrollBar::handle:vertical:hover { background: #98ACC9; }
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0; }
QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical { background: transparent; }
QToolTip { color: #FFFFFF; background: #243658; padding: 5px; border: none; }
"""


class DemoGUI(QWidget):
    def __init__(self):
        super().__init__()
        self.setObjectName("window")
        self.setWindowIcon(icon("logo", 48))
        self.setWindowTitle("訊息優先度分類｜課堂展示")
        self.dataset, self.current_filter = None, None
        self.rows = []
        self.active = None
        self.was_maximized = False
        self.process = None
        self.cache = {}
        self.outer = layout(self)
        self.build_header()

        self.content = layout(None, "v", (26, 20, 26, 24), 18)
        self.outer.addLayout(self.content, 1)
        self.overview = Overview()
        self.overview.chosen.connect(self.jump)
        self.content.addWidget(self.overview)
        self.panes = layout(None, "h", spacing=18)
        self.panes.addWidget(self.build_table(), 1)
        self.detail = Detail(lambda: self.step(-1), lambda: self.step(1), self.next_error)
        self.panes.addWidget(self.detail)
        self.content.addLayout(self.panes, 1)

        self.setMinimumSize(920, 555)
        area = QApplication.primaryScreen().availableGeometry()
        self.resize(min(1400, area.width()-45), min(875, area.height()-66))
        self.move(area.center()-self.rect().center())
        self.adapt()
        for keys, action in [
            ("Ctrl+F", self.focus_search), ("F11", self.fullscreen),
            ("Esc", self.escape), ("Ctrl+E", self.export), ("F5", self.reload),
        ]:
            QShortcut(QKeySequence(keys), self, activated=action)
        QTimer.singleShot(0, lambda: self.start("40"))

    def build_header(self):
        self.header = QFrame()
        self.header.setObjectName("header")
        self.top = layout(self.header, "h", (27, 0, 27, 0), 13)
        logo = QLabel()
        logo.setPixmap(icon("logo", 39).pixmap(QSize(39, 39)))
        self.top.addWidget(logo)
        self.top.addWidget(label("訊息優先度分類", 21, 700))
        self.top.addStretch()
        switch = QFrame()
        switch.setObjectName("switch")
        choices = layout(switch, "h", (4, 4, 4, 4), 2)
        self.datasets = {}
        for key, (title, _) in DATASETS.items():
            b = button(f"{title}  {key} 筆", "choice", lambda checked, k=key: self.start(k), height=34)
            b.setCheckable(True)
            choices.addWidget(b)
            self.datasets[key] = b
        switch.setFixedHeight(42)
        self.top.addWidget(switch)
        self.top.addSpacing(4)
        self.export_button = button(" 匯出 CSV", "primary", self.export, "export",
                                    "匯出整份測試集的預測結果  Ctrl+E", 41)
        self.export_button.setEnabled(False)
        self.top.addWidget(self.export_button)
        self.expand = button("", "nav", self.fullscreen, "expand", "全螢幕  F11", 41)
        self.expand.setFixedWidth(41)
        self.top.addWidget(self.expand)
        self.outer.addWidget(self.header)

    def build_table(self):
        panel = QFrame()
        panel.setObjectName("panel")
        root = layout(panel)
        self.toolbar = layout(None, "h", (16, 0, 16, 0), 10)
        self.tabs = {}
        for key, title in [(None, "全部"), *LABELS.items()]:
            b = button(title, "tab", lambda checked, k=key: self.set_filter(k), height=64)
            b.setCheckable(True)
            b.setChecked(key is None)
            self.toolbar.addWidget(b)
            self.tabs[key] = b
        self.toolbar.addStretch()
        self.errors = button("只看誤判", "errors", self.refresh, tip="只顯示模型預測和人工標註不同的訊息", height=34)
        self.errors.setCheckable(True)
        self.toolbar.addWidget(self.errors)
        self.search = QLineEdit()
        self.search.setPlaceholderText("搜尋寄件者或內容")
        self.search.setAccessibleName("搜尋寄件者或內容")
        self.search.setClearButtonEnabled(True)
        self.search.addAction(icon("search", 16), QLineEdit.LeadingPosition)
        self.search.setFixedHeight(34)
        self.search.textChanged.connect(self.refresh)
        self.toolbar.addWidget(self.search)
        root.addLayout(self.toolbar)
        self.table = QTableView()
        self.model = RowModel()
        self.table.setModel(self.model)
        self.table.setAccessibleName("測試訊息清單")
        self.table.setItemDelegate(RowPainter(self.table))
        self.head = TableHeader(self.table)
        self.table.setHorizontalHeader(self.head)
        self.head.setSectionResizeMode(0, QHeaderView.Stretch)
        self.head.sortRequested.connect(self.sort)
        self.table.setShowGrid(False)
        self.table.setMouseTracking(True)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.table.setVerticalScrollMode(QAbstractItemView.ScrollPerPixel)
        self.table.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.table.verticalHeader().hide()
        self.table.selectionModel().currentRowChanged.connect(self.select)
        self.table.setMinimumHeight(90)
        self.empty = label("正在載入模型…", 15, 500, MUTED)
        self.empty.setAlignment(Qt.AlignCenter)
        self.empty.setWordWrap(True)
        self.empty.setMargin(16)
        self.empty.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)
        self.table_stack = QStackedWidget()
        self.table_stack.addWidget(self.table)
        self.table_stack.addWidget(self.empty)
        self.table_stack.setCurrentIndex(1)
        root.addWidget(self.table_stack, 1)
        root.addWidget(separator())
        self.footer = layout(None, "h", (16, 0, 16, 0), 10)
        self.count = label("", 13, 500, MUTED)
        self.count.setFixedHeight(42)
        self.footer.addWidget(self.count)
        self.note = label("", 12, 400, "#90621C")
        self.note.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.note.setToolTipDuration(12000)
        self.note.setAlignment(Qt.AlignVCenter | Qt.AlignRight)
        self.footer.addWidget(self.note, 6)
        root.addLayout(self.footer)
        return panel

    def adapt(self):
        small = self.height() < 674
        compact = self.height() < 785
        narrow = self.width() < 1140
        margin = 15 if narrow or compact else 26
        gap = 9 if small else 12 if compact or narrow else 18
        self.top.setContentsMargins(margin, 0, margin, 0)
        self.content.setContentsMargins(margin, gap, margin, gap)
        self.content.setSpacing(gap)
        self.header.setFixedHeight(55 if small else 64 if compact else 75)
        self.overview.setFixedHeight(100 if small else 115 if compact else 144)
        self.panes.setSpacing(gap)
        self.detail.setFixedWidth(max(304, min(455, round(self.width()*.295))))
        self.detail.compact(compact, small)
        self.table.verticalHeader().setDefaultSectionSize(58 if small else 63 if compact else 70)
        for i, size in enumerate(([96, 87, 90, 64] if narrow else [110, 107, 107, 74]), 1):
            self.table.setColumnWidth(i, size)
        self.toolbar.setSpacing(4 if narrow else 10)
        for b in self.tabs.values():
            b.setFixedHeight(45 if small else 54 if compact else 64)
        self.search.setFixedWidth(162 if narrow else 206)
        self.count.setFixedHeight(31 if small else 34 if compact else 42)

    def resizeEvent(self, event):
        self.adapt()
        super().resizeEvent(event)

    def focus_search(self):
        self.search.setFocus()
        self.search.selectAll()

    def fullscreen(self):
        if self.isFullScreen():
            self.showMaximized() if self.was_maximized else self.showNormal()
        else:
            self.was_maximized = self.isMaximized()
            self.showFullScreen()
        self.expand.setIcon(icon("collapse" if self.isFullScreen() else "expand"))
        self.expand.setToolTip("離開全螢幕  Esc" if self.isFullScreen() else "全螢幕  F11")

    def escape(self):
        if self.isFullScreen():
            self.fullscreen()
        elif self.search.text():
            self.search.clear()
        else:
            self.set_filter(None, reset=True)

    def reload(self):
        self.cache.clear()
        self.start(self.dataset or "40")

    def signature(self, key):
        # 切回相同測試集可即時顯示。若模型或 CSV 更新，就重新運算。
        try:
            return tuple(p.stat().st_mtime_ns for p in (MODEL, DATASETS[key][1]))
        except OSError:
            return None

    def toggle_loading(self, busy):
        for k, b in self.datasets.items():
            b.setEnabled(not busy)
            b.setChecked(k == (self.requested if busy else self.dataset))
        self.export_button.setEnabled(not busy and bool(self.rows))
        self.overview.setEnabled(not busy)
        self.errors.setEnabled(not busy)
        self.search.setEnabled(not busy)
        for b in self.tabs.values():
            b.setEnabled(not busy)
        self.detail.setEnabled(not busy)
        if busy:
            self.count.setText("正在執行分類…")
            self.empty.setText("正在載入模型與測試集…")
            self.table_stack.setCurrentIndex(1)

    def start(self, key):
        if self.process is not None:
            return
        self.requested = key
        self.request_version = self.signature(key)
        if self.request_version and key in self.cache:
            version, packet = self.cache[key]
            if self.request_version == version:
                self.show_packet(packet)
                return
        self.toggle_loading(True)
        self.process = QProcess(self)
        self.process.finished.connect(self.receive)
        self.process.errorOccurred.connect(self.process_error)
        self.process.start(sys.executable, ["-X", "utf8", str(Path(__file__).resolve()), "--predict", key])

    def process_error(self, reason):
        if reason == QProcess.FailedToStart:
            self.receive(1)

    def receive(self, code=0, status=None):
        if self.process is None:
            return
        process, self.process = self.process, None
        process.deleteLater()
        try:
            output = bytes(process.readAllStandardOutput()).decode("utf-8")
            if code != 0 or not output:
                reason = bytes(process.readAllStandardError()).decode("utf-8", "replace")
                raise RuntimeError(reason[-700:] or "模型程序無法啟動，請確認 Python 環境。")
            packet = json.loads(output)
            if "error" in packet:
                raise ValueError(packet["error"])
            self.cache[self.requested] = (self.request_version, packet)
            self.show_packet(packet)
        except Exception as exc:
            self.toggle_loading(False)
            self.refresh()
            if not self.rows:
                self.empty.setText("無法載入資料，請檢查檔案後按 F5 重試。")
            QMessageBox.warning(self, "載入失敗", str(exc))

    def show_packet(self, packet):
        self.rows = packet["rows"]
        self.dataset = self.requested
        self.active = None
        self.head.sort_key = None
        self.head.reverse = False
        self.overview.rows = self.rows
        self.detail.next_bad.setEnabled(any(not r["correct"] for r in self.rows))
        notes, detail = [], []
        if packet["overlap"]:
            notes.append(f"訓練資料重疊 {packet['overlap']} 筆")
            detail.append("部分測試資料曾參與訓練，準確率可能偏高。")
        if packet["trained"] and packet["trained"] != packet["version"]:
            notes.append(f"scikit-learn 版本差異  {packet['trained']} / {packet['version']}")
            detail.append(f"訓練使用 scikit-learn {packet['trained']}，目前為 {packet['version']}，結果可能有差異。")
        self.note.setText("　".join(notes))
        self.note.setToolTip("\n".join(detail))
        self.toggle_loading(False)
        self.set_filter(None, reset=True)

    def set_filter(self, key, reset=False):
        self.current_filter = key
        for kind, b in self.tabs.items():
            b.setChecked(key == kind)
        if reset:
            self.search.blockSignals(True)
            self.search.clear()
            self.search.blockSignals(False)
            self.errors.setChecked(False)
        self.refresh()

    def sort(self, key):
        if self.head.sort_key == key:
            self.head.reverse = not self.head.reverse
        else:
            self.head.sort_key = key
            self.head.reverse = key == "confidence"
        self.head.viewport().update()
        self.refresh()

    def refresh(self, *_):
        if self.process is not None:
            return
        kw = self.search.text().strip().casefold()
        visible = []
        for row in self.rows:
            if self.errors.isChecked() and row["correct"]:
                continue
            if self.current_filter and row["predicted_label"] != self.current_filter:
                continue
            terms = (row["sender"], row["message"], row["predicted_label"], row["label"],
                     LABELS[row["predicted_label"]], LABELS[row["label"]])
            if not kw or any(kw in term.casefold() for term in terms):
                visible.append(row)
        key = self.head.sort_key
        if key:
            def value(row):
                if key in ("predicted_label", "label"):
                    return list(LABELS).index(row[key])
                return row[key].casefold() if isinstance(row[key], str) else row[key]
            visible.sort(key=value, reverse=self.head.reverse)
        self.model.reset_rows(visible)
        self.count.setText(f"顯示 {len(visible)} / {len(self.rows)} 筆")
        self.tabs[None].setText(f"全部  {len(self.rows)}" if self.rows else "全部")
        self.table_stack.setCurrentIndex(0 if visible else 1)
        self.head.viewport().update()
        if visible:
            pos = next((j for j, r in enumerate(visible) if r["id"] == self.active), 0)
            self.table.selectRow(pos)
            self.table.scrollTo(self.model.index(pos, 0))
        else:
            self.empty.setText("沒有符合條件的訊息，按 Esc 清除篩選。")
            self.detail.set_record(None, 0, 0)
            self.overview.active = None
            self.overview.update()

    def select(self, current, previous):
        if not current.isValid():
            return
        pos = current.row()
        row = self.model.rows[pos]
        self.active = self.overview.active = row["id"]
        self.overview.update()
        self.detail.set_record(row, pos, len(self.model.rows))

    def step(self, delta):
        pos = self.table.currentIndex().row()+delta
        if 0 <= pos < len(self.model.rows):
            self.table.selectRow(pos)
            self.table.scrollTo(self.model.index(pos, 0))

    def jump(self, i):
        if not self.rows or self.process is not None:
            return
        self.active = i
        if not any(row["id"] == i for row in self.model.rows):
            self.set_filter(None, reset=True)
        else:
            self.refresh()
        self.table.setFocus()

    def next_error(self):
        if not self.rows:
            return
        # 優先在篩選後的清單中尋找誤判。
        shown = self.model.rows
        pos = self.table.currentIndex().row()
        for row in shown[pos+1:]+shown[:pos+1]:
            if not row["correct"] and row["id"] != self.active:
                self.jump(row["id"])
                return
        for i in range(1, len(self.rows)+1):
            target = ((self.active or 0)+i) % len(self.rows)
            if not self.rows[target]["correct"]:
                self.jump(target)
                return

    def export(self):
        if self.process is not None or not self.rows:
            return
        try:
            OUTPUT.mkdir(parents=True, exist_ok=True)
            path = OUTPUT / f"demo_predictions_{self.dataset}.csv"
            with path.open("w", encoding="utf-8-sig", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=COLUMNS, extrasaction="ignore")
                writer.writeheader()
                writer.writerows(self.rows)
            QMessageBox.information(self, "匯出完成", f"已匯出全部 {len(self.rows)} 筆預測結果。\n{path}")
        except OSError as exc:
            QMessageBox.warning(self, "匯出失敗", str(exc))

    def closeEvent(self, event):
        if self.process is not None:
            process, self.process = self.process, None
            process.kill()
            process.waitForFinished(1000)
        super().closeEvent(event)


def application():
    QApplication.setAttribute(Qt.AA_EnableHighDpiScaling)
    QApplication.setAttribute(Qt.AA_UseHighDpiPixmaps)
    QApplication.setHighDpiScaleFactorRoundingPolicy(Qt.HighDpiScaleFactorRoundingPolicy.PassThrough)
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    app.setFont(font(14))
    palette = app.palette()
    palette.setColor(QPalette.Window, QColor("#FFFFFF"))
    palette.setColor(QPalette.Base, QColor("#FFFFFF"))
    palette.setColor(QPalette.Text, QColor(INK))
    palette.setColor(QPalette.WindowText, QColor(INK))
    palette.setColor(QPalette.Highlight, QColor(BLUE))
    palette.setColor(QPalette.PlaceholderText, QColor("#8392A8"))
    app.setPalette(palette)
    app.setStyleSheet(STYLE)
    return app


if __name__ == "__main__":
    app = application()
    window = DemoGUI()
    window.show()
    sys.exit(app.exec_())
