"""Galería de creaciones: tarjetas con miniatura, nombre, hora y estado de cada trabajo.

Las miniaturas las hace el servidor (`/jobs/<id>/thumb`): el modelo dibujado o su imagen. Se piden con
QNetworkAccessManager (sin bloquear la ventana) y se guardan en memoria; se vuelven a pedir cuando el trabajo
cambia de estado.
"""
from __future__ import annotations

import time

from PySide6.QtCore import QObject, QRect, QRectF, QSize, Qt, QUrl, Signal
from PySide6.QtGui import QColor, QFont, QLinearGradient, QPainter, QPainterPath, QPen, QPixmap
from PySide6.QtNetwork import QNetworkAccessManager, QNetworkReply, QNetworkRequest
from PySide6.QtWidgets import QListView, QListWidget, QStyle, QStyledItemDelegate

ROLE_JOB = Qt.UserRole + 1          # dict del trabajo
CARD_W, CARD_H = 140, 182

# Icono y familia de cada tipo de trabajo (para el filtro y el placeholder sin miniatura).
KIND_ICON = {
    "image_to_3d": "🖼", "text_to_3d": "✍", "texture": "🎨", "texture_upscale": "✨", "remesh": "🔷",
    "upres": "💎", "gameready": "🎮", "bake": "🔥", "parts": "🧩", "rig": "🦴", "mocap": "🎥",
    "export": "📦", "print3d": "🖨", "uv": "🗺", "transform": "📐", "edit": "🖌", "import": "📂",
    "vtuber": "🧍", "vtuber3d": "🧍", "vtuber2d": "🎭", "vtuber_character": "🎭", "vtuber_psd": "🗂",
}
FAMILY = {
    "image_to_3d": "3d", "text_to_3d": "3d", "import": "3d",
    "vtuber": "vtuber", "vtuber3d": "vtuber", "vtuber2d": "vtuber", "vtuber_character": "vtuber",
    "vtuber_psd": "vtuber",
}
STATUS_TEXT = {"queued": "En cola", "running": "Creando", "done": "Listo", "error": "Falló"}


def ago(ts: float) -> str:
    d = max(0, time.time() - ts)
    if d < 60:
        return "hace un momento"
    if d < 3600:
        return f"hace {int(d // 60)} min"
    if d < 86400:
        return f"hace {int(d // 3600)} h"
    if d < 86400 * 7:
        n = int(d // 86400)
        return "ayer" if n == 1 else f"hace {n} días"
    return time.strftime("%d/%m/%Y", time.localtime(ts))


class ThumbCache(QObject):
    """Pide miniaturas al servidor y avisa cuando llega una."""

    ready = Signal(str)

    def __init__(self, base_url_fn, parent=None):
        super().__init__(parent)
        self._base = base_url_fn
        self._net = QNetworkAccessManager(self)
        self._pix: dict[str, QPixmap] = {}
        self._key: dict[str, str] = {}      # id -> estado con el que se pidió
        self._busy: set[str] = set()

    def get(self, job: dict) -> QPixmap | None:
        jid, key = job["id"], f"{job['status']}:{len(job.get('outputs') or {})}"
        if self._key.get(jid) != key and jid not in self._busy:
            self._key[jid] = key
            self._busy.add(jid)
            reply = self._net.get(QNetworkRequest(QUrl(f"{self._base()}/jobs/{jid}/thumb")))
            reply.finished.connect(lambda r=reply, j=jid: self._done(r, j))
        return self._pix.get(jid)

    def _done(self, reply: QNetworkReply, jid: str):
        self._busy.discard(jid)
        if reply.error() == QNetworkReply.NoError:
            pm = QPixmap()
            if pm.loadFromData(bytes(reply.readAll())):
                self._pix[jid] = pm
                self.ready.emit(jid)
        reply.deleteLater()

    def clear(self):
        self._pix.clear()
        self._key.clear()


class JobCardDelegate(QStyledItemDelegate):
    """Dibuja cada trabajo como una tarjeta de cristal con miniatura."""

    def __init__(self, thumbs: ThumbCache, colors_fn, labels: dict, parent=None):
        super().__init__(parent)
        self.thumbs = thumbs
        self.colors = colors_fn
        self.labels = labels

    def sizeHint(self, option, index):  # noqa: N802
        return QSize(CARD_W, CARD_H)

    def paint(self, p: QPainter, option, index):
        job = index.data(ROLE_JOB)
        if not job:
            return
        c = self.colors()
        p.save()
        p.setRenderHint(QPainter.Antialiasing)
        p.setRenderHint(QPainter.SmoothPixmapTransform)
        r = QRectF(option.rect).adjusted(5, 5, -5, -5)
        sel = bool(option.state & QStyle.State_Selected)
        hover = bool(option.state & QStyle.State_MouseOver)

        # tarjeta
        path = QPainterPath()
        path.addRoundedRect(r, 14, 14)
        p.fillPath(path, QColor(c["panel2"]))
        if sel:
            g = QLinearGradient(r.topLeft(), r.bottomRight())
            g.setColorAt(0, QColor(c["accent"]))
            g.setColorAt(1, QColor(c["accent2"]))
            p.setPen(QPen(g, 2))
        else:
            p.setPen(QPen(QColor(c["accent3"] if hover else c["border"]), 1))
        p.drawPath(path)

        # miniatura
        tr = QRectF(r.x() + 7, r.y() + 7, r.width() - 14, r.width() - 14)
        tpath = QPainterPath()
        tpath.addRoundedRect(tr, 10, 10)
        g = QLinearGradient(tr.topLeft(), tr.bottomRight())
        g.setColorAt(0, QColor(c["bg2"]))
        g.setColorAt(1, QColor(c["panel"]))
        p.fillPath(tpath, g)
        pm = self.thumbs.get(job)
        p.setClipPath(tpath)
        if pm and not pm.isNull():
            s = pm.size().scaled(tr.size().toSize(), Qt.KeepAspectRatio)
            dst = QRectF(tr.x() + (tr.width() - s.width()) / 2, tr.y() + (tr.height() - s.height()) / 2,
                         s.width(), s.height())
            p.drawPixmap(dst.toRect(), pm)
        else:
            f = QFont(p.font())
            f.setPointSizeF(26)
            p.setFont(f)
            p.setPen(QColor(c["muted"]))
            p.drawText(tr, Qt.AlignCenter, KIND_ICON.get(job["kind"], "◆"))
        if job["status"] in ("queued", "running"):   # velo y barra de progreso encima
            p.fillRect(tr, QColor(0, 0, 0, 110))
            pr = QRectF(tr.x() + 10, tr.bottom() - 16, tr.width() - 20, 6)
            bg = QPainterPath()
            bg.addRoundedRect(pr, 3, 3)
            p.fillPath(bg, QColor(255, 255, 255, 40))
            fr = QRectF(pr.x(), pr.y(), pr.width() * max(0.03, float(job.get("progress") or 0)), pr.height())
            fg = QPainterPath()
            fg.addRoundedRect(fr, 3, 3)
            gg = QLinearGradient(pr.topLeft(), pr.topRight())
            gg.setColorAt(0, QColor(c["accent"]))
            gg.setColorAt(1, QColor(c["accent2"]))
            p.fillPath(fg, gg)
            f = QFont(p.font())
            f.setPointSizeF(15)
            f.setBold(True)
            p.setFont(f)
            p.setPen(QColor("#ffffff"))
            txt = f"{int((job.get('progress') or 0) * 100)}%" if job["status"] == "running" else "En cola"
            p.drawText(tr.adjusted(0, 0, 0, -18), Qt.AlignCenter, txt)
        p.setClipping(False)

        # chip de estado
        st = job["status"]
        col = QColor(c[{"queued": "muted", "running": "warn", "done": "ok", "error": "err"}.get(st, "muted")])
        f = QFont(p.font())
        f.setPointSizeF(7.5)
        f.setBold(True)
        p.setFont(f)
        text = STATUS_TEXT.get(st, st)
        w = p.fontMetrics().horizontalAdvance(text) + 18
        chip = QRectF(tr.right() - w - 6, tr.y() + 6, w, 18)
        cp = QPainterPath()
        cp.addRoundedRect(chip, 9, 9)
        p.fillPath(cp, QColor(10, 8, 24, 200))
        p.setPen(Qt.NoPen)
        p.setBrush(col)
        p.drawEllipse(QRectF(chip.x() + 7, chip.center().y() - 3, 6, 6))
        p.setPen(QColor("#ffffff"))
        p.drawText(chip.adjusted(15, 0, -4, 0), Qt.AlignVCenter | Qt.AlignLeft, text)

        # textos
        jp = job.get("params") or {}
        title = jp.get("batch_name") or self.labels.get(job["kind"], job["kind"])
        if jp.get("variation"):
            title += f" · var. {jp['variation']}"
        f = QFont(p.font())
        f.setPointSizeF(9)
        f.setBold(True)
        p.setFont(f)
        p.setPen(QColor(c["text"]))
        ty = tr.bottom() + 6
        tt = QRect(int(r.x() + 9), int(ty), int(r.width() - 18), 18)
        p.drawText(tt, Qt.AlignLeft | Qt.AlignVCenter, p.fontMetrics().elidedText(title, Qt.ElideRight, tt.width()))
        f.setBold(False)
        f.setPointSizeF(8)
        p.setFont(f)
        p.setPen(QColor(c["muted"]))
        sub = f"{KIND_ICON.get(job['kind'], '◆')}  {ago(job['created'])}"
        p.drawText(QRect(tt.x(), tt.bottom() + 1, tt.width(), 16), Qt.AlignLeft | Qt.AlignVCenter,
                   p.fontMetrics().elidedText(sub, Qt.ElideRight, tt.width()))
        p.restore()


def make_gallery(thumbs: ThumbCache, colors_fn, labels: dict) -> QListWidget:
    lw = QListWidget()
    lw.setObjectName("gallery")
    lw.setViewMode(QListView.IconMode)
    lw.setFlow(QListView.LeftToRight)
    lw.setWrapping(True)
    lw.setResizeMode(QListView.Adjust)
    lw.setMovement(QListView.Static)
    lw.setUniformItemSizes(True)
    lw.setGridSize(QSize(CARD_W, CARD_H))
    lw.setSpacing(0)
    lw.setMouseTracking(True)
    lw.setVerticalScrollMode(QListView.ScrollPerPixel)
    lw.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
    lw.setItemDelegate(JobCardDelegate(thumbs, colors_fn, labels, lw))
    thumbs.ready.connect(lambda _jid: lw.viewport().update())
    return lw
