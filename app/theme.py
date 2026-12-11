"""Temas de la app: Neón (por defecto, azul y morado neón) y Oscuro.

Estilo "premium": fondo con degradado profundo, paneles tipo cristal con bordes
finos y luminosos, pestañas en forma de píldora y botones principales con brillo.
"""
from __future__ import annotations

THEMES: dict[str, dict[str, str]] = {
    "neon": {
        "label": "Neón",
        "bg": "#05040c",
        "bg2": "#0d0a22",
        "panel": "#0e0c1f",
        "panel2": "#15122c",
        "glass": "rgba(22, 18, 48, 0.72)",
        "glass2": "rgba(34, 28, 72, 0.55)",
        "hover": "rgba(0, 229, 255, 0.07)",
        "border": "#2a2350",
        "border_soft": "rgba(140, 120, 255, 0.16)",
        "text": "#f1eeff",
        "muted": "#8b84bd",
        "accent": "#00e5ff",   # azul neón
        "accent2": "#b026ff",  # morado neón
        "accent3": "#5b6cff",  # punto medio del degradado
        "ok": "#39ff9f",
        "warn": "#ffd23f",
        "err": "#ff3d81",
        "viewer_bg": "#05040c",
        "grid1": "#4b2aa8",
        "grid2": "#15113a",
    },
    "dark": {
        "label": "Oscuro",
        "bg": "#17191e",
        "bg2": "#1f2229",
        "panel": "#22252c",
        "panel2": "#2a2e37",
        "glass": "rgba(40, 44, 54, 0.78)",
        "glass2": "rgba(52, 57, 70, 0.6)",
        "hover": "rgba(91, 124, 255, 0.08)",
        "border": "#3a3f4b",
        "border_soft": "rgba(255, 255, 255, 0.08)",
        "text": "#e4e6ec",
        "muted": "#979dab",
        "accent": "#5b7cff",
        "accent2": "#8a5bff",
        "accent3": "#7068ff",
        "ok": "#5ccf7a",
        "warn": "#e6b450",
        "err": "#ff6b6b",
        "viewer_bg": "#15171b",
        "grid1": "#3c414d",
        "grid2": "#262a32",
    },
}
DEFAULT_THEME = "neon"
FONT = "'Segoe UI Variable Text', 'Segoe UI'"


def palette(name: str) -> dict[str, str]:
    return THEMES.get(name, THEMES[DEFAULT_THEME])


def gradient(p: dict, vertical: bool = False) -> str:
    x2, y2 = (0, 1) if vertical else (1, 0)
    return (f"qlineargradient(x1:0, y1:0, x2:{x2}, y2:{y2}, stop:0 {p['accent']}, "
            f"stop:0.55 {p['accent3']}, stop:1 {p['accent2']})")


def stylesheet(name: str) -> str:
    p = palette(name)
    grad = gradient(p)
    window = (f"qlineargradient(x1:0, y1:0, x2:1, y2:1, stop:0 {p['bg']}, stop:0.6 {p['bg2']}, "
              f"stop:1 {p['bg']})")
    return f"""
* {{ font-family:{FONT}; font-size:10pt; }}
QWidget {{ background:transparent; color:{p['text']}; }}
QMainWindow, QDialog, QMessageBox {{ background:{window}; }}
QStackedWidget, QSplitter {{ background:transparent; }}
QLabel#muted {{ color:{p['muted']}; }}
QLabel#chip {{ color:{p['muted']}; background:{p['glass2']}; border:1px solid {p['border_soft']}; border-radius:11px; padding:3px 10px; font-size:9pt; }}
QLabel#title {{ font-size:19pt; font-weight:600; color:{p['text']}; }}
QLabel#subtitle {{ font-size:10.5pt; color:{p['muted']}; }}
QLabel#section {{ font-size:12pt; font-weight:600; color:{p['accent']}; padding-top:6px; }}
QPushButton#section {{ font-size:12pt; font-weight:600; color:{p['accent']}; padding:6px 0 0 0;
    border:none; background:transparent; text-align:left; }}
QPushButton#section:hover {{ color:{p['text']}; }}
QLabel#paneTitle {{ font-size:13pt; font-weight:600; color:{p['text']}; }}
QLabel#paneSub {{ color:{p['muted']}; }}
QLabel#kicker {{ font-size:8pt; font-weight:700; letter-spacing:2px; color:{p['accent']}; }}

QFrame#card, QWidget#pane {{ background:{p['glass']}; border:1px solid {p['border_soft']}; border-radius:16px; }}

QLineEdit, QPlainTextEdit, QSpinBox, QDoubleSpinBox, QComboBox {{
    background:{p['glass2']}; border:1px solid {p['border']}; border-radius:10px; padding:7px 10px;
    selection-background-color:{p['accent2']}; min-height:18px; }}
QLineEdit:hover, QPlainTextEdit:hover, QSpinBox:hover, QDoubleSpinBox:hover, QComboBox:hover {{
    border:1px solid {p['accent3']}; }}
QLineEdit:focus, QPlainTextEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus {{
    border:1px solid {p['accent']}; }}
QComboBox::drop-down {{ border:none; width:26px; }}
QLineEdit:disabled, QSpinBox:disabled, QDoubleSpinBox:disabled, QComboBox:disabled {{
    color:{p['muted']}; background:transparent; border:1px dashed {p['border_soft']}; }}
QComboBox QAbstractItemView {{ background:{p['panel']}; border:1px solid {p['border']}; border-radius:10px;
    padding:4px; selection-background-color:{p['glass2']}; selection-color:{p['accent']}; outline:0; }}
QSpinBox::up-button, QSpinBox::down-button, QDoubleSpinBox::up-button, QDoubleSpinBox::down-button {{
    border:none; width:18px; }}

QListWidget, QTableWidget {{ background:transparent; border:none; outline:0; }}
QListWidget::item {{ padding:7px 10px; margin:1px 0; border-radius:10px; }}
QListWidget::item:hover {{ background:{p['hover']}; }}
QListWidget::item:selected {{ background:{p['glass2']}; border:1px solid {p['accent']}; }}
QHeaderView::section {{ background:transparent; color:{p['muted']}; border:none;
    border-bottom:1px solid {p['border']}; padding:8px; font-weight:600; }}
QTableWidget {{ gridline-color:{p['border_soft']}; }}
QTableWidget::item:selected {{ background:{p['glass2']}; border:1px solid {p['accent']}; }}

QPushButton {{ background:{p['glass2']}; border:1px solid {p['border']}; border-radius:10px; padding:8px 14px; }}
QPushButton:hover {{ border:1px solid {p['accent']}; color:{p['accent']}; background:{p['hover']}; }}
QPushButton:pressed {{ background:{p['glass']}; }}
QPushButton:disabled {{ color:{p['muted']}; border-color:{p['border_soft']}; }}
QCheckBox:disabled {{ color:{p['border_soft']}; }}
QPushButton#primary {{ background:{grad}; color:#ffffff; font-weight:600; font-size:10.5pt; border:none;
    border-radius:12px; padding:11px 18px; }}
QPushButton#primary:hover {{ color:#ffffff; border:1px solid rgba(255,255,255,0.65); }}
QPushButton#primary:pressed {{ padding-top:12px; padding-bottom:10px; }}
QPushButton#chip {{ border-radius:14px; padding:5px 12px; font-size:9pt; }}
QPushButton#chip:checked {{ background:{grad}; color:#ffffff; border:none; font-weight:600; }}
QPushButton#step {{ background:{p['glass2']}; border:1px solid {p['border_soft']}; border-radius:14px;
    padding:9px 4px; font-size:9pt; color:{p['muted']}; min-height:40px; }}
QPushButton#step:hover {{ color:{p['text']}; border:1px solid {p['accent3']}; background:{p['hover']}; }}
QPushButton#step:checked {{ background:{grad}; color:#ffffff; border:none; font-weight:700; }}
QPushButton#primarySmall {{ background:{grad}; color:#ffffff; font-weight:600; border:none; border-radius:10px;
    padding:8px 12px; }}
QPushButton#primarySmall:hover {{ color:#ffffff; border:1px solid rgba(255,255,255,0.65); }}
QToolButton#iconBtn {{ font-size:13pt; padding:4px 10px; }}
QToolButton#iconBtn::menu-indicator {{ image:none; width:0; }}
QPushButton#ghost {{ background:transparent; border:1px solid {p['border_soft']}; border-radius:11px;
    padding:3px 10px; font-size:8.5pt; color:{p['muted']}; }}
QPushButton#ghost:hover {{ color:{p['accent']}; border:1px solid {p['accent3']}; }}
QLabel#detailTitle {{ font-weight:600; color:{p['text']}; }}
QPlainTextEdit#detail {{ background:transparent; border:none; padding:0; color:{p['muted']}; }}
QListWidget#gallery::item, QListWidget#gallery::item:selected, QListWidget#gallery::item:hover {{
    background:transparent; border:none; padding:0; margin:0; }}

QToolButton {{ background:transparent; border:1px solid transparent; border-radius:10px; padding:6px 12px; }}
QToolButton:hover {{ background:{p['hover']}; color:{p['accent']}; }}
QToolButton:checked {{ background:{p['glass2']}; border:1px solid {p['border_soft']}; color:{p['accent']}; }}
QToolButton#downloads {{ border:1px solid {p['accent2']}; color:{p['text']}; font-weight:600; }}
QToolButton#downloads[active="true"] {{ background:{grad}; color:#ffffff; border:none; }}

QTabWidget::pane {{ border:none; top:4px; }}
QTabWidget::tab-bar {{ alignment:left; }}
QTabBar {{ background:transparent; }}
QTabBar::tab {{ background:transparent; color:{p['muted']}; padding:7px 8px; margin:0 1px 0 0;
    border-radius:12px; border:1px solid transparent; }}
QTabBar::tab:hover {{ color:{p['text']}; background:{p['hover']}; }}
QTabBar::tab:selected {{ background:{grad}; color:#ffffff; font-weight:600; }}

QProgressBar {{ background:{p['glass2']}; border:1px solid {p['border_soft']}; border-radius:7px;
    text-align:center; height:14px; color:#ffffff; font-size:8.5pt; }}
QProgressBar::chunk {{ background:{grad}; border-radius:6px; }}

QGroupBox {{ background:{p['glass2']}; border:1px solid {p['border_soft']}; border-radius:14px;
    margin-top:18px; padding:14px 10px 10px 10px; }}
QFrame#subPanel {{ background:{p['glass2']}; border:1px solid {p['border_soft']}; border-radius:14px; }}
QGroupBox::title {{ subcontrol-origin: margin; left:14px; top:2px; color:{p['accent']}; font-weight:600; }}
QCheckBox {{ spacing:8px; }}
QCheckBox::indicator {{ width:18px; height:18px; border:1px solid {p['border']}; border-radius:6px;
    background:{p['glass2']}; }}
QCheckBox::indicator:hover {{ border:1px solid {p['accent']}; }}
QCheckBox::indicator:checked {{ background:{grad}; border:1px solid {p['accent']}; }}

QToolBar {{ background:rgba(8, 6, 20, 0.55); border:none; border-bottom:1px solid {p['border_soft']};
    spacing:6px; padding:8px 10px; }}
QToolBar::separator {{ background:{p['border_soft']}; width:1px; margin:6px 8px; }}
QStatusBar {{ background:transparent; color:{p['muted']}; border-top:1px solid {p['border_soft']}; }}
QScrollArea {{ background:transparent; border:none; }}
QScrollBar:vertical {{ background:transparent; width:8px; margin:4px 0; }}
QScrollBar::handle:vertical {{ background:{p['border']}; border-radius:4px; min-height:28px; }}
QScrollBar::handle:vertical:hover {{ background:{p['accent2']}; }}
QScrollBar:horizontal {{ background:transparent; height:8px; }}
QScrollBar::handle:horizontal {{ background:{p['border']}; border-radius:4px; }}
QScrollBar::add-line, QScrollBar::sub-line, QScrollBar::add-page, QScrollBar::sub-page {{
    height:0; width:0; background:transparent; }}
QSplitter::handle {{ background:transparent; width:8px; }}
QMenu {{ background:{p['panel']}; border:1px solid {p['border']}; border-radius:10px; padding:6px; }}
QMenu::item {{ padding:6px 18px; border-radius:6px; }}
QMenu::item:selected {{ background:{p['glass2']}; color:{p['accent']}; }}
QToolTip {{ background:{p['panel']}; color:{p['text']}; border:1px solid {p['accent']}; padding:6px; }}
"""
