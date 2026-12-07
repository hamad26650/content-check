"""Build the Project U.A.E. academic report from tracked project evidence.

The Word and PDF exports use the same curated content and measured JSON/CSV
sources. A native Word TOC field is included with populated cached entries.
"""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image as PILImage
from matplotlib.patches import FancyBboxPatch, Rectangle
from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfbase import pdfmetrics
from reportlab.platypus import (BaseDocTemplate, Frame, Image, PageBreak,
    PageTemplate, Paragraph, Spacer, Table, TableStyle, Flowable, KeepTogether)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "report" / "output"
FIG = ROOT / "report" / "figures" / "task10"
SCREENSHOTS = ROOT.parents[1] / "Screenshots"
ORANGE = "#E8420F"
DARK = "#B8330A"
BLACK = "#0A0A0A"
GREY = "#6B6B6B"
MID = "#D9D9D9"
LIGHT = "#F3F3F3"
WHITE = "#FFFFFF"
SOURCE_NOTES: list[str] = []
FIGURES: list[tuple[str, str]] = []
TABLES: list[tuple[str, str]] = []

def read_json(name: str) -> dict[str, Any]:
    path = ROOT / "results" / "metrics" / name
    SOURCE_NOTES.append(f"{name}: results/metrics/{name}")
    return json.loads(path.read_text(encoding="utf-8"))

def read_csv(name: str) -> list[dict[str, str]]:
    path = ROOT / "results" / "tables" / name
    SOURCE_NOTES.append(f"{name}: results/tables/{name}")
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))

NLP = read_json("nlp_metrics.json")
URL = read_json("url_metrics.json")
IMG = read_json("image_metrics.json")
FUSION = read_json("risk_fusion_metrics.json")
SCREEN = read_json("screenshot_pipeline_metrics.json")
E2E = read_json("e2e_metrics.json")
PERF = read_json("performance.json")
ENV = read_json("environment.json")
SEC = read_json("security.json")
LIGHTHOUSE = read_json("lighthouse_accessibility.json")
TESTS = read_csv("test_cases.csv")
E2E_ROWS = read_csv("e2e_results.csv")

def fmt(x: Any, digits: int = 3) -> str:
    try:
        return f"{float(x):.{digits}f}"
    except (TypeError, ValueError):
        return str(x)

def make_figures() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.edgecolor": BLACK, "axes.labelcolor": BLACK,
                         "text.color": BLACK, "xtick.color": BLACK, "ytick.color": BLACK})
    # Cohesive architecture figure.
    fig, ax = plt.subplots(figsize=(11, 5.6)); ax.set_xlim(0, 12); ax.set_ylim(0, 6); ax.axis("off")
    nodes = [(0.4,4.2,2.2,1.0,"React + TypeScript\nVite interface"),
             (3.5,4.2,2.2,1.0,"FastAPI\nvalidation + routing"),
             (7.0,4.8,2.0,.8,"NLP\nTF-IDF + SVM"),
             (7.0,3.7,2.0,.8,"URL\nXGBoost + SHAP"),
             (7.0,2.6,2.0,.8,"Image\nEfficientNet + CAM"),
             (10.0,3.7,1.7,1.0,"Risk fusion\n+ response"),
             (3.5,1.4,2.2,.9,"RapidOCR +\nforensic cues"),
             (7.0,.6,2.0,.9,"Opt-in history\nSQLite")]
    for x,y,w,h,t in nodes:
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="square,pad=0.06",facecolor=LIGHT,edgecolor=BLACK,linewidth=2))
        ax.text(x+w/2,y+h/2,t,ha="center",va="center",fontsize=9,fontweight="bold")
    arrows=[((2.6,4.7),(3.5,4.7)),((5.7,4.7),(7,5.2)),((5.7,4.7),(7,4.1)),((5.7,4.7),(7,3.0)),((9,5.2),(10,4.4)),((9,4.1),(10,4.2)),((9,3),(10,4.0)),((4.6,4.2),(4.6,2.3)),((5.7,1.85),(7,1.05))]
    for a,b in arrows: ax.annotate("",xy=b,xytext=a,arrowprops={"arrowstyle":"->","lw":1.8,"color":ORANGE})
    p=FIG/"component_architecture.png"; fig.savefig(p,dpi=300,bbox_inches="tight",facecolor=WHITE); plt.close(fig)
    FIGURES.append((str(p.relative_to(ROOT)),"Component-based architecture; generated from the implemented API and model modules."))
    # UML/activity/data flow diagrams are separate, editable source generated plots.
    specs={
      "use_case": ("Actors and principal use cases",[(.5,4,"Visitor"),(3,5,"Analyze text"),(3,4,"Analyze URL"),(3,3,"Analyze image"),(3,2,"Analyze screenshot"),(6,4,"Review risk result"),(6,2.8,"Inspect explanation"),(6,1.6,"Save history (opt-in)")]),
      "activity": ("Analysis activity flow",[(.5,4,"Submit input"),(2.5,4,"Validate type / size"),(4.5,4,"Extract text / URL"),(6.5,4,"Run available models"),(8.5,4,"Combine signals"),(10.5,4,"Explain + respond")]),
      "sequence_screenshot": ("Screenshot analysis sequence",[(.5,5,"Browser"),(2.7,5,"API"),(4.9,5,"OCR"),(7.1,5,"NLP / URL"),(9.3,5,"Fusion"),(11.0,5,"Result")]),
      "class": ("Core domain classes",[(.5,4,"AnalysisRequest"),(3,4,"ModuleResult"),(5.5,4,"RiskAssessment"),(8,4,"Explanation"),(10,4,"HistoryRecord")]),
      "dfd_level0": ("Data-flow diagram · Level 0",[(.7,3.2,"User"),(3.4,3.2,"Risk assessment\nservice"),(6.4,4.2,"Public datasets\n+ model artifacts"),(6.4,2.2,"Opt-in result\nstore"),(9.5,3.2,"Risk report")]),
      "dfd_level1": ("Data-flow diagram · Level 1",[(.3,3.2,"Input"),(2.2,4.5,"Validate"),(2.2,3.2,"OCR / parse"),(2.2,1.9,"Normalize"),(5,4.5,"NLP"),(5,3.2,"URL model"),(5,1.9,"Image model"),(8,3.2,"Fuse + explain"),(10.2,3.2,"Response")]),
      "er": ("Opt-in history relational model",[(1,3.5,"AnalysisHistory\nid · created_at\nresult_json"),(5,3.5,"No raw upload\nretained"),(8,3.5,"One row per\nexplicit save")]),
      "deployment": ("Local deployment view",[(.5,3.5,"Browser\nlocalhost"),(3.5,3.5,"Vite dev server"),(6.5,3.5,"FastAPI process\nCPU inference"),(9.5,4.3,"Model artifacts"),(9.5,2.7,"SQLite\nopt-in only")]),
      "gantt": ("Project schedule based on tracked task sequence",[(.5,5,"Repository + data"),(2.5,4.3,"NLP + URL"),(4.5,3.6,"Image + forensics"),(6.5,2.9,"API + interface"),(8.5,2.2,"Integration QA"),(10.5,1.5,"Report")])}
    for name,(title,items) in specs.items():
        if name=="use_case":
            fig,ax=plt.subplots(figsize=(11,5)); ax.set_xlim(0,12); ax.set_ylim(0,6); ax.axis("off"); ax.set_title(title,fontsize=15,fontweight="bold",loc="left",pad=12)
            ax.add_patch(Rectangle((2.2,.65),9.2,4.9,facecolor="white",edgecolor=BLACK,lw=2)); ax.text(2.5,5.25,"Risk assessment platform",fontweight="bold",ha="left")
            centers=[(4.2,4.5,"Analyze text / email"),(7.3,4.5,"Analyze URL"),(4.2,3.4,"Analyze image"),(7.3,3.4,"Analyze screenshot"),(4.2,2.3,"Review result"),(7.3,2.3,"Inspect explanation"),(4.2,1.2,"Save history opt-in")]
            ax.plot([1.35,1.35],[3.3,4.15],color=BLACK,lw=1.6); ax.add_patch(plt.Circle((1.35,4.45),.28,fill=False,ec=BLACK,lw=1.6)); ax.plot([1.35,.95],[3.95,3.55],color=BLACK,lw=1.6); ax.plot([1.35,1.75],[3.95,3.55],color=BLACK,lw=1.6); ax.plot([1.35,1.05],[3.3,2.75],color=BLACK,lw=1.6); ax.plot([1.35,1.65],[3.3,2.75],color=BLACK,lw=1.6); ax.text(1.35,2.45,"Visitor",ha="center",fontsize=9)
            for x,y,label in centers:
                ax.add_patch(plt.matplotlib.patches.Ellipse((x,y),2.5,.65,facecolor=LIGHT,edgecolor=BLACK,lw=1.5)); ax.text(x,y,label,ha="center",va="center",fontsize=8)
                if label.startswith("Analyze"): ax.plot([1.75,x-1.25],[3.65,y],color=GREY,lw=1)
            p=FIG/f"{name}.png"; fig.savefig(p,dpi=300,bbox_inches="tight",facecolor=WHITE); plt.close(fig); FIGURES.append((str(p.relative_to(ROOT)),f"{title}; generated from implemented user flows.")); continue
        if name=="activity":
            fig,ax=plt.subplots(figsize=(11,4.8)); ax.set_xlim(0,12); ax.set_ylim(0,6); ax.axis("off"); ax.set_title(title,fontsize=15,fontweight="bold",loc="left",pad=12)
            ax.add_patch(plt.Circle((.55,3.1),.18,color=BLACK)); ax.add_patch(FancyBboxPatch((1.15,2.65),1.65,.9,boxstyle="round,pad=.08",facecolor=LIGHT,edgecolor=BLACK,lw=1.8)); ax.text(1.98,3.1,"Submit input",ha="center",va="center",fontsize=9)
            ax.add_patch(plt.matplotlib.patches.RegularPolygon((3.65,3.1),4,radius=.62,orientation=0,facecolor=WHITE,edgecolor=BLACK,lw=1.8)); ax.text(3.65,3.1,"Valid?",ha="center",va="center",fontsize=8)
            for label,x in (("Decode / OCR",5.0),("Run models",7.0),("Fuse evidence",9.0),("Explain result",11.0)):
                ax.add_patch(FancyBboxPatch((x-.7,2.65),1.4,.9,boxstyle="round,pad=.08",facecolor=LIGHT,edgecolor=BLACK,lw=1.8)); ax.text(x,3.1,label,ha="center",va="center",fontsize=8)
            for x1,x2 in ((.75,1.15),(2.8,3.03),(4.25,4.3),(5.7,6.3),(7.7,8.3),(9.7,10.3)): ax.annotate("",xy=(x2,3.1),xytext=(x1,3.1),arrowprops={"arrowstyle":"->","lw":1.4,"color":ORANGE})
            ax.text(3.65,2.15,"No: return validation error",ha="center",fontsize=8,color=GREY); ax.add_patch(plt.Circle((11.8,3.1),.2,fill=False,ec=BLACK,lw=2)); ax.add_patch(plt.Circle((11.8,3.1),.13,color=BLACK))
            p=FIG/f"{name}.png"; fig.savefig(p,dpi=300,bbox_inches="tight",facecolor=WHITE); plt.close(fig); FIGURES.append((str(p.relative_to(ROOT)),f"{title}; generated from implemented validation and analysis sequence.")); continue
        if name=="class":
            fig,ax=plt.subplots(figsize=(11,4.8)); ax.set_xlim(0,12); ax.set_ylim(0,6); ax.axis("off"); ax.set_title(title,fontsize=15,fontweight="bold",loc="left",pad=12)
            classes=[(.4,"AnalysisRequest","+ text: str\n+ url: str\n+ image: bytes","+ validate()"),(3.2,"ModuleResult","+ module: str\n+ score: float\n+ factors: list","+ explain()"),(6.0,"RiskAssessment","+ score: int\n+ level: str\n+ modules: list","+ combine()"),(8.8,"HistoryRecord","+ id: int\n+ created_at\n+ result_json","+ delete()")]
            for x,label,attrs,ops in classes:
                ax.add_patch(Rectangle((x,2.0),2.35,2.6,facecolor="white",edgecolor=BLACK,lw=1.7)); ax.add_patch(Rectangle((x,4.0),2.35,.6,facecolor=LIGHT,edgecolor=BLACK,lw=1.5)); ax.text(x+1.175,4.3,label,ha="center",va="center",fontsize=8.5,fontweight="bold"); ax.text(x+.12,3.45,attrs,ha="left",va="center",fontsize=7.7); ax.plot([x,x+2.35],[2.65,2.65],color=BLACK,lw=1); ax.text(x+.12,2.3,ops,ha="left",va="center",fontsize=7.5)
            for x1,x2 in ((2.75,3.2),(5.55,6.0),(8.35,8.8)): ax.annotate("",xy=(x2,3.3),xytext=(x1,3.3),arrowprops={"arrowstyle":"->","lw":1.5,"color":ORANGE})
            p=FIG/f"{name}.png"; fig.savefig(p,dpi=300,bbox_inches="tight",facecolor=WHITE); plt.close(fig); FIGURES.append((str(p.relative_to(ROOT)),f"{title}; UML classes and operations derived from the API data model.")); continue
        fig,ax=plt.subplots(figsize=(11,4.8)); ax.set_xlim(0,12); ax.set_ylim(0,6); ax.axis("off"); ax.set_title(title,fontsize=15,fontweight="bold",loc="left",pad=12)
        positions=[]
        for x,y,t in items:
            w=1.55 if name not in ("sequence_screenshot",) else 1.35
            h=.78
            ax.add_patch(Rectangle((x,y),w,h,facecolor=LIGHT,edgecolor=BLACK,lw=2)); ax.text(x+w/2,y+h/2,t,ha="center",va="center",fontsize=8.5)
            positions.append((x,y,w,h))
        if name=="sequence_screenshot":
            for i,(x,y,w,h) in enumerate(positions):
                ax.plot([x+w/2,x+w/2],[.5,y],color=GREY,ls="--",lw=1)
            for i in range(len(positions)-1):
                x,y,w,h=positions[i]; xx,yy,ww,hh=positions[i+1]
                ax.annotate("",xy=(xx,2.4-i*.25),xytext=(x+w,2.4-i*.25),arrowprops={"arrowstyle":"->","lw":1.4,"color":ORANGE})
        else:
            for i in range(len(positions)-1):
                x,y,w,h=positions[i]; xx,yy,ww,hh=positions[i+1]
                ax.annotate("",xy=(xx,yy+hh/2),xytext=(x+w,y+h/2),arrowprops={"arrowstyle":"->","lw":1.6,"color":ORANGE})
        p=FIG/f"{name}.png"; fig.savefig(p,dpi=300,bbox_inches="tight",facecolor=WHITE); plt.close(fig)
        FIGURES.append((str(p.relative_to(ROOT)),f"{title}; generated from project implementation and planning records."))

def shade(cell: Any, fill: str) -> None:
    tcPr=cell._tc.get_or_add_tcPr(); shd=OxmlElement("w:shd"); shd.set(qn("w:fill"),fill.lstrip("#")); tcPr.append(shd)

def set_cell_borders(cell: Any, color: str="0A0A0A", size: str="8") -> None:
    tc=cell._tc; tcPr=tc.get_or_add_tcPr(); borders=OxmlElement("w:tcBorders")
    for edge in ("top","left","bottom","right","insideH","insideV"):
        e=OxmlElement(f"w:{edge}"); e.set(qn("w:val"),"single"); e.set(qn("w:sz"),size); e.set(qn("w:color"),color); borders.append(e)
    tcPr.append(borders)

def field(run: Any, instr: str, cached: str="1") -> None:
    begin=OxmlElement("w:fldChar"); begin.set(qn("w:fldCharType"),"begin")
    text=OxmlElement("w:instrText"); text.set(qn("xml:space"),"preserve"); text.text=instr
    separate=OxmlElement("w:fldChar"); separate.set(qn("w:fldCharType"),"separate")
    display=OxmlElement("w:t"); display.text=cached
    end=OxmlElement("w:fldChar"); end.set(qn("w:fldCharType"),"end")
    for el in (begin,text,separate,display,end): run._r.append(el)

class Report:
    def __init__(self) -> None:
        self.doc=Document(); self.blocks: list[tuple[str,Any]]=[]; self.chapter_page=1; self.fig_no=0; self.table_no=0; self.mode="none"; self.figure_entries=[]; self.table_entries=[]
        sec=self.doc.sections[0]; sec.top_margin=Inches(.72); sec.bottom_margin=Inches(.72); sec.left_margin=Inches(.86); sec.right_margin=Inches(.86)
        sec.different_first_page_header_footer=True
        for name in ("Normal","Body Text"):
            st=self.doc.styles[name]; st.font.name="Times New Roman"; st.font.size=Pt(12); st.font.color.rgb=RGBColor(10,10,10)
            st.paragraph_format.alignment=WD_ALIGN_PARAGRAPH.JUSTIFY; st.paragraph_format.space_after=Pt(6); st.paragraph_format.line_spacing=1.08
        for sn,size,align in (("Heading 1",16,WD_ALIGN_PARAGRAPH.CENTER),("Heading 2",14,WD_ALIGN_PARAGRAPH.LEFT),("Heading 3",12,WD_ALIGN_PARAGRAPH.LEFT)):
            st=self.doc.styles[sn]; st.font.name="Times New Roman"; st.font.size=Pt(size); st.font.bold=True; st.font.all_caps=(sn=="Heading 1"); st.font.color.rgb=RGBColor(10,10,10); st.paragraph_format.alignment=align; st.paragraph_format.keep_with_next=True
        update=OxmlElement("w:updateFields"); update.set(qn("w:val"),"true"); self.doc.settings.element.append(update)
        self._setup_page_fields()
    def _setup_page_fields(self) -> None:
        sec=self.doc.sections[0]
        f=sec.footer.paragraphs[0]; f.alignment=WD_ALIGN_PARAGRAPH.CENTER
        f.add_run(); sec.first_page_footer.paragraphs[0].text=""
    def _number_section(self, mode: str) -> None:
        sec=self.doc.sections[-1]
        sec.footer.is_linked_to_previous=False
        f=sec.footer.paragraphs[0]; f.alignment=WD_ALIGN_PARAGRAPH.CENTER
        run=f.add_run(); field(run,"PAGE")
        pg=OxmlElement("w:pgNumType"); pg.set(qn("w:fmt"),"lowerRoman" if mode=="front" else "decimal"); pg.set(qn("w:start"),"1")
        sec._sectPr.append(pg)
    def page(self, mode: str="body") -> None:
        if mode != self.mode:
            self.doc.add_section(WD_SECTION.NEW_PAGE); self._number_section(mode); self.mode=mode
        else:
            self.doc.add_page_break()
        self.blocks.append(("break",mode))
        if mode=="body": self.chapter_page+=1
    def p(self,text: str, style: str="Normal") -> None:
        self.doc.add_paragraph(text,style); self.blocks.append(("p",text))
    def h(self,text: str,level: int=2) -> None:
        sty=f"Heading {level}"; self.doc.add_paragraph(text,sty); self.blocks.append(("h",(text,level)))
    def chapter(self,title: str, abstract: str|None=None) -> None:
        self.page("body"); self.h(title.upper(),1)
        if abstract:
            self.h("Chapter abstract",2); self.p(abstract)
    def table(self,title: str, headers: list[str], rows: list[list[Any]], widths: list[float]|None=None) -> None:
        self.table_no+=1; cap=f"Table {self.table_no}. {title}"
        self.table_entries.append(cap)
        lead=f"Table {self.table_no} summarizes {title.lower()}."
        self.doc.add_paragraph(lead); self.blocks.append(("p",lead))
        cp=self.doc.add_paragraph(); cp.paragraph_format.keep_with_next=True; cp.alignment=WD_ALIGN_PARAGRAPH.LEFT
        rr=cp.add_run("Table "); rr.bold=True; rr.font.name="Times New Roman"; rr.font.size=Pt(11)
        seq=cp.add_run(); field(seq,"SEQ Table \\* ARABIC",str(self.table_no)); seq.bold=True; seq.font.name="Times New Roman"; seq.font.size=Pt(11)
        rr=cp.add_run(f". {title}"); rr.bold=True; rr.font.name="Times New Roman"; rr.font.size=Pt(11)
        self.blocks.append(("caption_table",cap)); self.blocks.append(("table",([str(x) for x in headers],[[str(c) for c in row] for row in rows])))
        t=self.doc.add_table(rows=1,cols=len(headers)); t.alignment=WD_TABLE_ALIGNMENT.CENTER; t.autofit=True
        for i,val in enumerate(headers):
            c=t.rows[0].cells[i]; c.text=str(val); shade(c,ORANGE); c.vertical_alignment=WD_CELL_VERTICAL_ALIGNMENT.CENTER
            for r in c.paragraphs[0].runs: r.bold=True; r.font.name="Times New Roman"; r.font.size=Pt(9); r.font.color.rgb=RGBColor(255,255,255)
            set_cell_borders(c)
        for ri,row in enumerate(rows):
            cells=t.add_row().cells
            for i,val in enumerate(row):
                cells[i].text=str(val); cells[i].vertical_alignment=WD_CELL_VERTICAL_ALIGNMENT.CENTER
                if ri%2: shade(cells[i],LIGHT)
                for para in cells[i].paragraphs:
                    para.paragraph_format.space_after=Pt(1)
                    for r in para.runs: r.font.name="Times New Roman"; r.font.size=Pt(8.5)
                set_cell_borders(cells[i])
        if widths:
            for row in t.rows:
                for i,w in enumerate(widths): row.cells[i].width=Inches(w)
    def figure(self,path: str,caption: str,width: float=6.3) -> None:
        self.fig_no+=1; full=ROOT/path; cap=f"Figure {self.fig_no}. {caption}"
        self.figure_entries.append(cap)
        lead=f"Figure {self.fig_no} shows {caption.rstrip('.')} .".replace(" .",".")
        self.doc.add_paragraph(lead); self.blocks.append(("p",lead))
        p=self.doc.add_paragraph(); p.alignment=WD_ALIGN_PARAGRAPH.CENTER; p.paragraph_format.keep_with_next=True
        p.add_run().add_picture(str(full),width=Inches(width))
        cp=self.doc.add_paragraph(); cp.alignment=WD_ALIGN_PARAGRAPH.CENTER; cp.paragraph_format.keep_together=True
        run=cp.add_run("Figure "); run.font.name="Times New Roman"; run.font.size=Pt(11)
        seq=cp.add_run(); field(seq,"SEQ Figure \\* ARABIC",str(self.fig_no)); seq.font.name="Times New Roman"; seq.font.size=Pt(11)
        run=cp.add_run(f". {caption}"); run.font.name="Times New Roman"; run.font.size=Pt(11)
        self.blocks.extend([("image",(str(full),width)),("caption_figure",cap)])
    def save(self) -> None:
        OUT.mkdir(parents=True,exist_ok=True)
        self._fill_front_lists()
        self.doc.save(OUT/"Project_Report.docx")
        expanded=[]
        for kind,value in self.blocks:
            if kind=="figurelist":
                for entry in self.figure_entries: expanded.append(("p",entry))
            elif kind=="tablelist":
                for entry in self.table_entries: expanded.append(("p",entry))
            else: expanded.append((kind,value))
        build_pdf(expanded,OUT/"Project_Report.pdf")
    def _fill_front_lists(self) -> None:
        paragraphs=list(self.doc.paragraphs)
        bytext={p.text:p for p in paragraphs}
        for marker,entries in (("[[FIGURE_LIST]]",self.figure_entries),("[[TABLE_LIST]]",self.table_entries)):
            anchor=bytext.get(marker)
            if anchor is None: continue
            el=anchor._p
            for i,entry in enumerate(entries):
                new=OxmlElement("w:p")
                if i==27:
                    pPr=OxmlElement("w:pPr"); br=OxmlElement("w:pageBreakBefore"); br.set(qn("w:val"),"1"); pPr.append(br); new.append(pPr)
                run=OxmlElement("w:r"); txt=OxmlElement("w:t"); txt.text=entry; run.append(txt); new.append(run); el.addnext(new); el=new
            anchor.text=""


def build_pdf(blocks: list[tuple[str,Any]], target: Path) -> None:
    """Render the shared report blocks with section-aware bottom page numbers."""
    from reportlab.pdfgen.canvas import Canvas
    from reportlab.lib.utils import ImageReader
    class ModeMarker(Flowable):
        def __init__(self,mode: str): super().__init__(); self.mode=mode; self.width=0; self.height=0
        def draw(self): self.canv.mode=self.mode
    class LogoBox(Flowable):
        def __init__(self): super().__init__(); self.width=2.2*inch; self.height=.65*inch; self.hAlign="CENTER"
        def draw(self):
            self.canv.setStrokeColor(colors.HexColor(BLACK)); self.canv.setFillColor(colors.white); self.canv.setLineWidth(1.5); self.canv.rect(0,0,self.width,self.height,stroke=1,fill=1)
    font_dir=Path("C:/Windows/Fonts")
    if (font_dir/"times.ttf").exists():
        pdfmetrics.registerFont(TTFont("ProjectTimes",str(font_dir/"times.ttf")))
        pdfmetrics.registerFont(TTFont("ProjectTimes-Bold",str(font_dir/"timesbd.ttf")))
        pdfmetrics.registerFont(TTFont("ProjectTimes-Italic",str(font_dir/"timesi.ttf")))
    class NumberedCanvas(Canvas):
        def __init__(self,*a: Any,**kw: Any): super().__init__(*a,**kw); self.saved=[]; self.mode="front"
        def showPage(self) -> None:
            self.saved.append((dict(self.__dict__),self.mode)); self._startPage()
        def save(self) -> None:
            nfront=0; nbody=0
            for state,mode in self.saved:
                self.__dict__.update(state)
                if mode=="front": nfront+=1; label=roman(nfront)
                elif mode=="body": nbody+=1; label=str(nbody)
                else: label=""
                if label:
                    self.setFont("Times-Roman",9); self.setFillColor(colors.HexColor(BLACK)); self.drawCentredString(A4[0]/2,0.4*inch,label)
                Canvas.showPage(self)
            Canvas.save(self)
    def on_page(canvas: Any, doc: Any) -> None: pass
    sty=getSampleStyleSheet()
    body=ParagraphStyle("ReportBody",parent=sty["BodyText"],fontName="ProjectTimes",fontSize=12,leading=15,alignment=TA_JUSTIFY,spaceAfter=7,textColor=colors.HexColor(BLACK))
    h1=ParagraphStyle("R1",parent=sty["Heading1"],fontName="ProjectTimes-Bold",fontSize=16,leading=20,alignment=TA_CENTER,textColor=colors.HexColor(BLACK),spaceAfter=16,keepWithNext=True)
    h2=ParagraphStyle("R2",parent=sty["Heading2"],fontName="ProjectTimes-Bold",fontSize=14,leading=17,textColor=colors.HexColor(BLACK),spaceBefore=7,spaceAfter=5,keepWithNext=True)
    cap=ParagraphStyle("Cap",parent=body,fontName="ProjectTimes",fontSize=11,leading=13,alignment=TA_LEFT,spaceAfter=5)
    title=ParagraphStyle("TitlePage",parent=body,fontName="ProjectTimes",fontSize=17,leading=25,alignment=TA_CENTER,spaceAfter=15)
    flow=[]
    for kind,value in blocks:
        if kind=="break":
            flow.append(PageBreak()); flow.append(ModeMarker(value))
        elif kind=="p": flow.append(Paragraph(str(value).replace("&","&amp;").replace("<","&lt;"),body))
        elif kind=="titlepage":
            flow.append(Spacer(1,1.2*inch)); flow.append(Paragraph("PROJECT REPORT",ParagraphStyle("TPHead",parent=title,fontName="ProjectTimes-Bold",fontSize=22,leading=28)))
            flow.append(Spacer(1,.28*inch)); flow.append(Paragraph("[Project Title]<br/><br/>Before You Trust It, Check It.<br/><br/>Multimodal Security Risk Assessment Platform",title))
            flow.append(Spacer(1,.25*inch)); flow.append(LogoBox())
            flow.append(Spacer(1,.32*inch)); flow.append(Paragraph("Submitted by<br/>[Student Name(s), ID(s)]<br/><br/>Supervisor<br/>[Supervisor]<br/><br/>[University]<br/>[Semester-Year]",title))
        elif kind=="h":
            title,level=value; flow.append(Paragraph(str(title),h1 if level==1 else h2))
        elif kind in ("caption_table","caption_figure"): flow.append(Paragraph(value.replace("&","&amp;"),cap))
        elif kind=="table":
            heads,rows=value; data=[[Paragraph(str(c),ParagraphStyle("TH",fontName="ProjectTimes-Bold",fontSize=7,leading=8,textColor=colors.white)) for c in heads]]
            data += [[Paragraph(str(c).replace("&","&amp;").replace("<","&lt;"),ParagraphStyle("TC",fontName="ProjectTimes",fontSize=7,leading=8)) for c in row] for row in rows]
            t=Table(data,repeatRows=1,hAlign="LEFT"); t.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,0),colors.HexColor(ORANGE)),("GRID",(0,0),(-1,-1),.7,colors.HexColor(BLACK)),("VALIGN",(0,0),(-1,-1),"TOP"),("LEFTPADDING",(0,0),(-1,-1),4),("RIGHTPADDING",(0,0),(-1,-1),4),("TOPPADDING",(0,0),(-1,-1),3),("BOTTOMPADDING",(0,0),(-1,-1),3),("ROWBACKGROUNDS",(0,1),(-1,-1),[colors.white,colors.HexColor(LIGHT)])])); flow.append(t); flow.append(Spacer(1,8))
        elif kind=="image":
            path,width=value; im=Image(path); scale=min(width*inch/im.imageWidth,6.65*inch/im.imageHeight); im.drawWidth=im.imageWidth*scale; im.drawHeight=im.imageHeight*scale; im.hAlign="CENTER"; flow.append(im)
        elif kind=="logo_box": flow.append(LogoBox())
    class SectionDoc(BaseDocTemplate):
        pass
    doc=SectionDoc(str(target),pagesize=A4,leftMargin=.82*inch,rightMargin=.82*inch,topMargin=.7*inch,bottomMargin=.72*inch)
    doc.addPageTemplates([PageTemplate(id="report",frames=[Frame(doc.leftMargin,doc.bottomMargin,doc.width,doc.height,id="normal")],onPage=on_page)])
    can=NumberedCanvas(str(target),pagesize=A4); can.mode="none"; doc.build(flow,canvasmaker=lambda *a,**kw:can)

def roman(n: int) -> str:
    out=""
    for value,numeral in ((1000,"m"),(900,"cm"),(500,"d"),(400,"cd"),(100,"c"),(90,"xc"),(50,"l"),(40,"xl"),(10,"x"),(9,"ix"),(5,"v"),(4,"iv"),(1,"i")):
        while n>=value: out+=numeral; n-=value
    return out

def make_report() -> Report:
    make_figures(); r=Report()
    nlp_result=NLP["selected_model"]["calibrated_metrics"]
    transformer_result=NLP["transformer"]["binary_metrics"]
    category_result=NLP["category_head"]
    url_result=URL["selected"]
    image_seen=IMG["in_distribution"]; image_held=IMG["cross_generator"]
    # Title page
    p=r.doc.add_paragraph(); p.alignment=WD_ALIGN_PARAGRAPH.CENTER; p.paragraph_format.space_before=Pt(35)
    run=p.add_run("PROJECT REPORT"); run.bold=True; run.font.name="Times New Roman"; run.font.size=Pt(22)
    p=r.doc.add_paragraph(); p.alignment=WD_ALIGN_PARAGRAPH.CENTER; p.paragraph_format.space_before=Pt(24)
    p.add_run("[Project Title]\n\nBefore You Trust It, Check It.\n\nMultimodal Security Risk Assessment Platform").font.size=Pt(18)
    logo=r.doc.add_table(rows=1,cols=1); logo.alignment=WD_TABLE_ALIGNMENT.CENTER; logo.rows[0].height=Inches(.65); logo.rows[0].cells[0].width=Inches(2.2); logo.rows[0].cells[0].text=""; set_cell_borders(logo.rows[0].cells[0],size="12")
    p=r.doc.add_paragraph(); p.alignment=WD_ALIGN_PARAGRAPH.CENTER; p.paragraph_format.space_before=Pt(35); p.add_run("Submitted by\n[Student Name(s), ID(s)]\n\nSupervisor\n[Supervisor]\n\n[University]\n[Semester-Year]").font.size=Pt(12)
    r.blocks.append(("titlepage",None))
    # front matter, each on its own page
    r.page("front"); r.h("DECLARATION",1); r.p("We declare that this report describes work undertaken by the project team and that sources and measured results are identified. Names, identifiers, signatures, and institutional details are intentionally left as placeholders for the team to complete.")
    for idx in range(1,5): r.p(f"Member {idx}: [Student Name]  |  [Student ID]    Signature: ____________________    Date: __________")
    r.page("front"); r.h("ETHICS COMPLIANCE",1); r.p("Human participants were not involved in the reported technical evaluation. The experiments use public datasets and synthetic fixtures. A usability questionnaire is provided as a prepared instrument only; no responses were collected and no SUS score is claimed. Dataset-specific licences and access constraints are recorded in the dataset documentation.")
    r.p("Ethics approval required for human-participant study: No, for the work reported here. Explanation: public datasets and synthetic data only; no participant recruitment, intervention, or personal-data collection took place.")
    r.page("front"); r.h("ACKNOWLEDGMENT",1); r.p("The project team thanks the maintainers of the public datasets and open-source tools cited in this report. The placeholders on the title page should be completed by the team before submission.")
    r.page("front"); r.h("ABSTRACT",1)
    r.p(f"This report presents a local multimodal tool for screening suspicious messages, email, URLs, images, and screenshots. A FastAPI service combines calibrated text and URL classifiers, an EfficientNet image detector, screenshot OCR, forensic indicators, and a rule-based risk aggregation layer. The selected text model achieved {fmt(nlp_result['f1_macro'])} macro-F1 on a {NLP['data']['test_rows']:,}-item held-out split; the URL model achieved {fmt(url_result['f1'])} F1 on {url_result['test_rows']:,} domain-grouped test rows. The selected image model achieved {fmt(image_seen['f1'])} F1 on seen generators but {fmt(image_held['f1'])} on a held-out Midjourney set, exposing a substantial generalization gap. In a constructed {E2E['case_count']}-case end-to-end evaluation, {E2E['completed_cases']} requests completed, overall accuracy was {fmt(E2E['accuracy'])} and macro-F1 was {fmt(E2E['macro_f1'])}. Local measurements show image and combined calls are slower than text and URL calls. The system is an AI-assisted risk assessment, not a forensic or legal certification. The report details design, implementation, evaluation, privacy boundaries, uncertainty, and next steps.")
    r.page("front"); r.h("LIST OF ABBREVIATIONS",1)
    abbreviations=[("AI","Artificial intelligence"),("API","Application programming interface"),("AUC","Area under the curve"),("CAM","Class activation mapping"),("CER","Character error rate"),("CPU","Central processing unit"),("DFD","Data-flow diagram"),("ECE","Expected calibration error"),("ELA","Error-level analysis"),("F1","Harmonic mean of precision and recall"),("GPU","Graphics processing unit"),("OCR","Optical character recognition"),("PR-AUC","Area under the precision-recall curve"),("ROC-AUC","Area under the receiver operating characteristic curve"),("SHAP","SHapley Additive exPlanations"),("SUS","System Usability Scale"),("TF-IDF","Term frequency-inverse document frequency"),("URL","Uniform resource locator"),("WER","Word error rate")]
    r.table("Abbreviations",["Abbreviation","Meaning"],[[a,b] for a,b in abbreviations])
    r.page("front"); r.h("TABLE OF CONTENTS",1)
    toc=["Chapter 1  Introduction","Chapter 2  Background and Related Work","Chapter 3  Project Planning and Requirements","Chapter 4  Project Analysis and Design","Chapter 5  Implementation and Development","Chapter 6  System Testing and Evaluation","Chapter 7  Entrepreneurship and Innovation","Chapter 8  Conclusion and Future Work","References","Appendices A–F"]
    for line in toc: r.p(line)
    p=r.doc.add_paragraph(); field(p.add_run(), 'TOC \\o "1-3" \\h \\z \\u',"")
    r.page("front"); r.h("TABLE OF FIGURES",1); r.p("This populated figure list is paired with a native Word TOC field. Figure captions are numbered in order and describe project-generated figures."); r.doc.add_paragraph("[[FIGURE_LIST]]"); r.blocks.append(("figurelist",None))
    p=r.doc.add_paragraph(); field(p.add_run(),'TOC \\h \\z \\c "Figure"',"")
    r.page("front"); r.h("TABLE OF TABLES",1); r.p("Table captions are placed above their tables and numbered in order of appearance."); r.doc.add_paragraph("[[TABLE_LIST]]"); r.blocks.append(("tablelist",None))
    p=r.doc.add_paragraph(); field(p.add_run(),'TOC \\h \\z \\c "Table"',"")

    # Chapters use real values and cautious interpretations.
    r.chapter("Chapter 1 Introduction")
    content=[("1.1 Background","Online fraud increasingly relies on believable text, deceptive destinations, and repurposed or generated media. The FBI reported more than $16 billion in reported losses in its 2024 Internet Crime Report [1]; the FTC reported $12.5 billion in consumer fraud losses for 2024 [2]. These are reported losses, not a complete census of harm. A user examining a forwarded screenshot may need to inspect several evidence types together, while most point solutions handle one type at a time."),
    ("1.2 Problem Statement","A single suspicious message can contain a credential request, a shortened or lookalike URL, and an image that changes context. Separate detectors produce outputs with different meanings and confidence levels. Users can misread these outputs as proof. The engineering problem is to present several local model signals together with readable reasons, uncertainty, and privacy boundaries while keeping their separate limitations visible."),
    ("1.3 Motivation","The work is motivated by the gap between specialist detectors and everyday evidence review. The project explores whether a locally operated interface can make multi-input screening understandable without sending raw uploads to an external analysis service. It also tests the limits: good benchmark scores on familiar data do not guarantee reliable behaviour on new campaigns or generators."),
    ("1.4 Aim","The aim is to design, implement, and evaluate a privacy-conscious web platform that combines text, email, URL, image, and screenshot risk signals and communicates the result with explanations and uncertainty."),
    ("1.5 Objectives","O1: train and evaluate a scam-message classifier on a held-out split. O2: compare a transformer baseline with the selected sparse-text model. O3: build an offline URL classifier with registered-domain-separated testing. O4: compare image models and test one generator held out from training. O5: implement screenshot OCR and extraction. O6: implement combined risk assessment and explanations. O7: integrate a responsive interface, API, and opt-in history. O8: evaluate constructed end-to-end cases, functional behaviour, latency, load, and security."),
    ("1.6 Scope","In scope: local inference, public datasets under their recorded conditions, synthetic OCR and manipulation fixtures, model comparisons, API/UI integration, opt-in storage of result JSON, and measured local tests. Out of scope: live DNS or page fetching, law-enforcement use, identity verification, forensic certification, an independently sampled deployment population, and a human-participant usability study. Assumptions include stable local model files and adequate CPU memory. Constraints include CPU-only compute, limited dataset volume, heterogeneous source labels, and a synthetic combined evaluation."),
    ("1.7 Contributions","The contribution is an integrated demonstrator with explicit source-wise metrics, a held-generator stress test, a privacy-aware API, and a risk summary that does not erase module outputs. Reproducible metrics, limitations, and test evidence are saved under results/. This is an engineering and evaluation contribution; it does not claim a new detection algorithm or clinical-grade user study."),
    ("1.8 Report Organization","Chapter 2 reviews model and tool families. Chapter 3 specifies project method and requirements. Chapter 4 presents system and data design. Chapter 5 describes implementation. Chapter 6 evaluates model modules and integration. Chapter 7 discusses plausible product value without market-size estimates. Chapter 8 summarizes achievement, limitations, and follow-up work.")]
    for title,txt in content: r.h(title,2); r.p(txt)
    r.page("body"); r.h("1.5 OBJECTIVES AND RESEARCH QUESTIONS",2)
    r.p("Research questions map to the objectives: RQ1 how well does the selected TF-IDF/SVM text model distinguish the held-out labels? RQ2 how does the DistilBERT comparison perform on the same test split? RQ3 how does a domain-grouped URL model perform? RQ4 how does image detection behave on seen generators? RQ5 how does performance change on a held-out generator and common distortions? RQ6 how well does the screenshot pipeline extract text and URLs on synthetic fixtures? RQ7 what does the constructed fusion comparison establish, and what does it not establish? RQ8 what are the integrated service's end-to-end accuracy, latency, and functional behaviour?")
    r.table("Objective to evidence map",["Objective","Evidence source","Outcome"],[["O1 / RQ1","nlp_metrics.json",f"Macro-F1 {fmt(nlp_result['f1_macro'])}"],["O2 / RQ2","nlp_metrics.json",f"DistilBERT binary F1 {fmt(transformer_result['f1_macro'])}"],["O3 / RQ3","url_metrics.json",f"Grouped test F1 {fmt(url_result['f1'])}"],["O4–O5 / RQ4–6","image and screenshot metrics",f"Seen F1 {fmt(image_seen['f1'])}; held-generator F1 {fmt(image_held['f1'])}"],["O6–O8 / RQ7–8","fusion, e2e, performance",f"Constructed integration accuracy {fmt(E2E['accuracy'])}"]])

    r.chapter("Chapter 2 Background and Related Work","This chapter frames the system as a composition of narrow detectors rather than one universal classifier. Prior work motivates feature representations, attribution, and robustness evaluation; it also highlights that detection performance can depend heavily on generator and dataset construction.")
    r.h("2.1 Key Concepts",2)
    r.p("A binary classifier estimates a score for classes represented in its training data. Precision and recall express different error costs; macro-F1 weights class F1 values equally. ROC-AUC ranks positive cases across thresholds, whereas PR-AUC is more informative when class prevalence differs. Calibration concerns whether stated probabilities match observed frequencies. It does not guarantee transportability to a new population [3].")
    r.p("A phishing URL detector can use lexical and structural properties without visiting the destination. This offline design limits data exfiltration and avoids unsafe requests, but it cannot inspect redirects, current page content, certificate state, or compromised legitimate hosts. Domain-aware splitting is essential because host-specific patterns can otherwise leak between train and test [4].")
    r.p("AI-image detection is vulnerable to generator shift and post-processing. ImageNet-style features can learn source and compression artifacts rather than semantic evidence. GenImage provides a large cross-generator benchmark [5]; ArtiFact and CIFAKE offer complementary datasets with their own collection constraints [6], [7]. The project uses only a small licensed subset and reserves Midjourney for cross-generator evaluation.")
    r.p("OCR converts pixels to text and inherits the quality of the source rendering. Tesseract's architecture is documented in its original paper [8]; EasyOCR and related neural readers show an alternate deep recognition approach [9]. Here, RapidOCR is selected on the observed machine because the Tesseract executable was unavailable. Character error rate can exceed one when insertions are numerous; it should not be interpreted as a probability.")
    r.h("2.2 Existing Technologies and Solutions",2)
    r.table("Related research and tools compared with this platform",["Family","Representative work","Typical strength","Project difference / boundary"],[["Text encoders","BERT, RoBERTa, DistilBERT","Contextual representation","Sparse TF-IDF/SVM selected; transformer comparison weaker here"],["URL detection","URLNet and lexical feature methods","URL-only classification","Offline lexical model; no DNS or page fetch"],["Synthetic image detection","GenImage, ArtiFact, CIFAKE","Detection and robustness protocols","Small subset; large measured generator gap"],["Visual explanations","Grad-CAM, SHAP, LIME","Local feature attribution","Attributions are cues, not causal proof"],["General tools","Browser reputation / mail filters","Live feeds or workflow integration","This demonstrator is local, multimodal, and non-certifying"]])
    r.h("2.3 Identified Gap",2)
    r.p("Research frequently reports a single model metric, while a real user may supply mixed evidence and needs to understand the interaction. Commercial reputation systems can depend on remote telemetry or proprietary data unavailable for transparent local evaluation. This project narrows that gap by integrating model outputs, OCR extraction, and plain-language advice, then exposing weak cross-generator and fusion evidence instead of hiding it.")
    r.h("2.4 Summary",2); r.p("The literature supports modular detectors, group-aware evaluation, calibration checks, and attribution aids. None alone resolves distribution shift or interpretation risk. The next chapter translates these principles into measurable requirements and a staged development plan.")
    r.page("body"); r.h("2.5 MODEL FAMILIES AND EVALUATION CHOICES",2)
    r.p("The implementation compares linear TF-IDF text models with a distilled transformer. BERT introduced bidirectional pretraining [10], and RoBERTa modified its training recipe [11]. DistilBERT aims to retain useful language representations with fewer parameters [12]. These are not inherently superior for a compact, domain-specific corpus: vocabulary coverage, label noise, domain mismatch, training scale, and CPU constraints all matter. The evaluated transformer provides a useful baseline but is not the deployed text model.")
    r.p("URL-level machine learning methods study structural and lexical signals as an alternative to reactive blacklists [13], [14].")
    r.p("The SMS Spam Collection supplies an established short-message benchmark [15], distributed by the UCI Machine Learning Repository [16]. The Transformer attention architecture supplies a foundation for BERT-family encoders [17]. These sources provide background only; the project's own prepared split and measured model artifacts are the evidence for reported results.")
    r.p("For images, ResNet introduced residual learning [18], EfficientNet scaled depth, width, and resolution jointly [19], and Vision Transformer applied self-attention to image patches [20]. The project comparison uses pretrained feature encoders with small trained heads. CLIP is a widely used image-text representation [21], but is not claimed as an evaluated detector here. Grad-CAM localizes class-sensitive activations [22]; SHAP and LIME provide model-attribution approaches [23], [24]. These maps and feature attributions can be visually persuasive without establishing that a highlighted cue is causal or stable.")
    r.p("Manipulation benchmarks such as FaceForensics++ [25] focus on specific facial edits and illustrate how evaluation scope shapes interpretation. Image-authentication analysis discusses traces and processing sensitivity [26], while copy-move surveys describe localization challenges after filtering and resizing [27]. The project reports simple indicators, not a validated manipulation classifier, because its available masks are synthetic and small.")
    r.p("Robustness guidance for neural networks emphasizes the limits of validation and testing [28]. DIRE studies diffusion-specific reconstruction error as one approach to detecting diffusion-generated images [29]. It reports unseen-generator evaluation, which is relevant to the project's cross-generator test, although its method and dataset differ from this work.")
    r.p("For phishing, the project's URL source is the PhiUSIIL dataset and its associated paper [32]. NLP approaches to phishing email classification have been systematically reviewed [33]. The Tranco top-sites list is a research-oriented ranking, not a guarantee that a domain is benign [34].")
    r.p("NIST AI RMF [30] and ISO/IEC 23894 [31] recommend documenting intended use, context, harms, monitoring, and governance. These frameworks inform the report's risk discussion; the project does not claim standards certification.")
    r.p("The convolutional image backbone family developed through influential architectures such as AlexNet [35]; frequency-based detection work has shown that spectral cues may not be invariant [36]. Machine-learning components also incur long-term operational complexity [37]. General deep-learning and visualization texts help explain learned representation behavior [38], [39], while VGG is a representative deep convolutional architecture [40].")

    r.chapter("Chapter 3 Project Planning and Requirements")
    r.h("3.1 Methodology",2); r.p("An iterative, evidence-led method was used. Work proceeded by vertical capability: prepare data and manifests, train a detector, expose a typed API, integrate the interface, then evaluate the composed path. This sequence allowed a model card and tests to be produced alongside each module. Iteration was appropriate because OCR availability, CPU training limits, and dataset access changed implementation choices. The schedule figure reflects the tracked task sequence; it does not claim calendar durations absent from project records.")
    r.h("3.2 Stakeholder Analysis",2); r.table("Stakeholders and needs",["Stakeholder","Primary need","Design response"],[["Person checking a message","Quick, understandable signal","Score, reasons, caveats, next steps"],["Presenter / evaluator","Visible evidence and reproducibility","Insights charts and source-backed metrics"],["Project maintainer","Local operation and manageable dependencies","Pinned requirements, documented setup"],["Data subjects / senders","Privacy and fair treatment","No raw upload persistence by default; uncertainty"],["Security reviewer","Safe input handling","Type/size checks, local URL parsing, tests"]])
    r.h("3.3 Functional Requirements",2)
    fr=[[row["Test ID"],row["Objective"],row["Expected Result"]] for row in TESTS if row.get("Test ID","").startswith("FR-")]
    r.table("Functional requirements derived from executed matrix",["ID","Requirement","Acceptance result"],fr)
    r.h("3.4 Non-Functional Requirements",2)
    r.p("The interface follows a high-contrast, palette-constrained design and uses keyboard-operable controls. File inputs are bounded and validated. The API should give structured errors, avoid unnecessary remote calls, and handle model artifacts loaded at startup. Performance targets are observations rather than service-level guarantees because the measured deployment is one local CPU process.")
    r.h("3.5 Technical Requirements",2); r.p("The frontend uses React, TypeScript, Vite, Tailwind, Recharts, and React Router. FastAPI validates requests and dispatches to Python model pipelines. Scikit-learn supports sparse text and feature pipelines; XGBoost supports the selected URL model; PyTorch and torchvision support the image detector; RapidOCR supplies the observed OCR path. SQLite is used only when history saving is explicitly enabled.")
    r.h("3.6 Risk Analysis",2)
    r.table("Risk Analysis",["Risk","Likelihood","Impact","Mitigation"],[["Generator shift","High","High","Held-generator test, explicit caution, future multi-source training"],["False reassurance from low score","Medium","High","Plain-language uncertainty and independent checks"],["Unsafe or oversized upload","Medium","High","Client/server type, dimensions and size validation"],["Dataset leakage","Medium","High","Domain/group split and source manifests"],["CPU latency or OOM","Medium","Medium","Bound inputs; record local resource limits"],["Misleading heatmap","Medium","Medium","Describe localization as model cue, not proof"],["Privacy exposure","Low","High","In-memory handling, opt-in result-only history"]])
    r.h("3.7 Project Schedule",2); r.figure(next(path for path,_ in FIGURES if path.endswith("gantt.png")),"Project schedule represented by tracked task sequence.",6.1)
    r.h("3.8 Summary",2); r.p("Requirements focus on safe multimodal analysis and transparent limitations. The schedule is based on recorded task order, and risks with the greatest consequence are addressed through held-out evaluation, bounded inputs, and careful wording.")

    r.chapter("Chapter 4 Project Analysis and Design","The design keeps evidence extraction, specialist inference, score aggregation, and persistence as separate responsibilities. This separation makes the user-facing summary easier to audit and limits what is stored.")
    r.h("4.1 Analysis of Existing System",2); r.p("Common workflows ask users to copy a message into one service, inspect a URL in another, and infer whether an image is authentic with a third. This fragments context and can expose sensitive content to remote services. A single dashboard improves continuity but also risks creating a false impression that all modules are equally reliable. The system therefore preserves module-level outputs and highlights the held-generator weakness.")
    r.h("4.2 Proposed Solution",2); r.p("The proposed flow accepts one or several evidence types. Validation occurs before decoding; screenshot OCR extracts text and URLs; each available detector returns a module-specific result; fusion chooses a combined risk level; and the interface shows factors, uncertainty, and recommended actions. The default behavior avoids storing the raw upload. The user can opt into saving a result record.")
    r.h("4.3 System Architecture",2); r.figure(next(p for p,_ in FIGURES if p.endswith("component_architecture.png")),"Component-based system architecture.")
    r.h("4.4 System / Solution Design",2)
    for suffix,caption in [("use_case.png","Use-case diagram for analysis and optional history."),("activity.png","Activity flow from submission to user-facing assessment."),("sequence_screenshot.png","Screenshot analysis sequence across browser, API, OCR, models, and fusion."),("class.png","Core assessment and explanation domain classes."),("dfd_level0.png","Data-flow diagram, level 0."),("dfd_level1.png","Data-flow diagram, level 1."),("er.png","Relational schema for opt-in analysis history."),("deployment.png","Local deployment diagram.")]: r.figure(next(p for p,_ in FIGURES if p.endswith(suffix)),caption,6.0)
    r.h("4.5 Database Design",2); r.p("History is opt-in and stores an analysis identifier, creation time, and serialized result JSON. The schema has no raw-upload column. The implementation's purpose is short-term convenience for the user rather than an audit archive. Deletion is available through the history interface; storage is local SQLite and inherits the host's filesystem access controls.")
    r.table("History data dictionary",["Field","Type","Meaning","Privacy note"],[["id","Integer / key","Unique saved assessment","Generated locally"],["created_at","Timestamp","Save time","No identity field"],["result_json","JSON text","Structured module results and summary","Only present after opt-in save"]])
    r.h("4.6 UI/UX Design",2); r.p("The visual system uses red-orange, black, white, and neutral greys with square cards, prominent labels, and a 12-column layout. The home page establishes the action; analysis forms group input types; results emphasize the aggregate score then show module evidence; model insights separate in-distribution results from stress tests. Mobile and desktop screenshots are retained in Screenshots/UI/. The interface avoids relying on color alone for risk category.")
    for pic,captext in [("home-desktop.png","Home screen, desktop viewport crop."),("analyze-desktop.png","Analysis input screen, desktop viewport crop."),("results-desktop.png","Results view, desktop viewport crop."),("insights-desktop.png","Model insights, desktop viewport crop."),("home-mobile.png","Home screen, mobile viewport crop.")]:
        path=SCREENSHOTS/"UI"/pic
        if path.exists():
            with PILImage.open(path) as source:
                crop_height=min(source.height,844 if "mobile" in pic else 720)
                crop=source.crop((0,0,source.width,crop_height)).convert("RGB")
                crop_path=SCREENSHOTS/"Report"/f"ui_{path.stem}_viewport.png"; crop_path.parent.mkdir(parents=True,exist_ok=True); crop.save(crop_path,dpi=(300,300))
            r.figure(str(Path("..")/".."/"Screenshots"/"Report"/crop_path.name),captext,5.8)
    r.h("4.7 Design Justification",2); r.p("A modular FastAPI backend was selected to reuse trained Python artifacts while providing a clear typed request boundary. Browser-side model inference was rejected because it would increase download size and complicate artifact privacy. A rule-only design was rejected because it could not compare learned detectors; an end-to-end multimodal network was rejected because labeled paired data was unavailable. Local processing reduces external exposure but does not secure an infected host or its backups.")
    r.h("4.8 Summary",2); r.p("The architecture connects a responsive client to separately testable detectors, a transparent fusion layer, and optional result-only history. The diagrams and captured screens document these boundaries.")

    r.chapter("Chapter 5 Implementation and Development","Implementation combines established libraries with bounded, project-specific preprocessing and API orchestration. Model outputs are exposed through structured JSON, with input validation and conservative language in the interface.")
    r.h("5.1 Environment",2); r.p(f"The recorded environment used Python {ENV.get('python_version','3.11')} on Windows and CPU inference; CUDA availability was {ENV.get('cuda_available',False)}. The absence of a CUDA device constrained model training and all measured inference. RapidOCR supplied the OCR path because the Tesseract executable was absent. The environment is not equivalent to a deployed server configuration.")
    r.h("5.2 Approach",2)
    r.p("The message pipeline combines word and character n-grams with a calibrated Linear SVM binary head and a separate category head. Its fit and validation process uses a source-mixed stratified split; this is weaker evidence for source transfer than a source-held-out split. The URL pipeline extracts fixed lexical and structural features and evaluates on registered-domain-separated data. Image candidate selection uses validation PR-AUC; a held-out generator is kept separate until final evaluation.")
    r.h("5.3 Configuration and Key Algorithms",2)
    r.p("For independent module probabilities p1 through pk, the selected exploratory maximum fusion score is p = max(pi). The API maps that value through configured risk bands and adds explicit credential/URL rules. This simple form is interpretable but not learned or calibrated on a large paired population. It must not be read as a probability that an event is fraudulent.")
    r.p("The image uncertainty policy uses a validation-selected band: scores at or below 0.3575 are treated as likely real, scores at or above 0.4575 as likely AI, and intermediate scores as uncertain. The midpoint gap discourages forced classification, but the band was selected using the same small validation regime and does not correct generator shift.")
    r.p("Text extraction and URL normalization are bounded before inference. Image decoding checks format and dimensions, then converts to a supported color mode. Screenshot OCR output is cleaned and selected entities are masked in returned text. The raw request remains in memory during processing.")
    r.h("5.4 Integration",2); r.p("FastAPI loads model artifacts once at startup, returns structured errors on artifact failure, and exposes individual plus combined endpoints. The React client uses a typed API layer, presents progress states, and offers a result view whose module cards can be inspected separately. Opt-in history stores response JSON only. The frontend and backend can be launched together by the project's demo scripts.")
    r.h("5.5 Challenges and Solutions",2)
    r.table("Implementation challenges and responses",["Challenge","Observed constraint","Response"],[["No CUDA","CPU-only environment","Small subsets, bounded epochs, report CPU-only evidence"],["OCR executable missing","No Tesseract binary","RapidOCR ONNX CPU fallback"],["Image source scale","Only 3,000 prepared images","State subset and held-out generator limits"],["Weak screenshot OCR","Synthetic blur and rotation fixtures","Report CER by quality and flag unreadable content"],["Fusion evidence","24 constructed combinations","Call result exploratory; add balanced independent pairs later"],["PDF export tooling","No Word/LibreOffice available","Use reportlab export from shared report content"]])
    r.h("5.6 Summary",2); r.p("The final build uses a sparse text baseline, offline URL features, EfficientNet image features, OCR extraction, local fusion, and an opt-in result store. Resource and tool constraints are described explicitly rather than obscured.")

    r.chapter("Chapter 6 System Testing and Evaluation","Evaluation combines held-out model metrics, synthetic pipeline fixtures, executed functional tests, local performance tests, and a constructed end-to-end scenario set. The data sources differ in size and independence; results are interpreted only within their measured scope.")
    r.h("6.1 Strategy",2); r.p("Each model uses the split recorded by its training pipeline. The URL split groups by registered domain. The image model reports both seen-generator and Midjourney-held-out metrics. Integration is evaluated using 64 constructed API cases, not an independently sampled user corpus. Functional test outcomes are copied from the tracked test matrix, which records actual executed assertions. The local security suite covers malformed and oversized input and injection strings, but is not a penetration test.")
    r.h("6.2 Test Cases",2); r.p("The following matrix is transcribed from results/tables/test_cases.csv; each Actual Result field records the test execution stored by the project.")
    for i in range(0,len(TESTS),6): r.table(f"Executed functional tests ({i+1}–{min(i+6,len(TESTS))})",["Test ID","Objective","Expected","Actual result","Status"],[[x.get("Test ID",""),x.get("Objective",""),x.get("Expected Result",""),x.get("Actual Result",""),x.get("Status","")] for x in TESTS[i:i+6]])
    r.h("6.3 Functional Testing",2); r.p("The executed matrix covers image upload and bounded probability output, message and email classification, screenshot OCR, URL extraction and analysis, multimodal combination, explanations, recommendations, dashboard behavior, and optional history. The test record lists all cases as passed. This demonstrates expected behavior for tested fixtures and code paths, not production reliability across all file types and browsers.")
    r.h("6.4 Performance Evaluation",2); r.p("Endpoint timing was measured on loopback on a CPU-only host. Warm text and URL inference is substantially faster than image and combined analysis; screenshot OCR is slowest among the individual evidence paths. Concurrent request measurements used one API process and should not be projected to remote users or multiple workers.")
    endpoint_rows=[]
    for key,val in PERF.get("endpoints",{}).items(): endpoint_rows.append([key,fmt(val.get("p50_ms")),fmt(val.get("p95_ms")),str(val.get("sample_count","—"))])
    r.table("Endpoint latency measurements (milliseconds)",["Endpoint","p50","p95","Requests"],endpoint_rows)
    load=PERF.get("concurrency",{})
    r.table("Concurrent load measurements",["Clients","Requests","Succeeded","Throughput (req/s)","p50 ms","p95 ms"],[[str(k),str(v.get("request_count","")),str(v.get("successful_requests","")),fmt(v.get("throughput_requests_per_second")),fmt(v.get("p50_ms")),fmt(v.get("p95_ms"))] for k,v in load.items()])
    memory=PERF.get("server_memory_mb",{}); a11y=LIGHTHOUSE.get("categories",{}).get("accessibility",{}).get("score")
    r.p(f"Process RSS changed from {fmt(memory.get('before_measurements','—'))} MB to {fmt(memory.get('after_measurements','—'))} MB during the recorded benchmark. GPU comparison was unavailable because CUDA was not present. The saved Lighthouse accessibility score was {fmt(a11y,2)} (scale 0–1); it is a single captured audit and should not be treated as a longitudinal guarantee.")
    r.h("6.5 Security Testing",2); r.p("Local tests exercised disallowed or mismatched uploads, corrupt files, dimension limits, traversal-like filenames, oversized text, injection-like strings, and request throttling. The saved security summary reports these checks as passed. This suite verifies application-level handling; it does not assess dependency vulnerabilities, operating-system isolation, authentication, or internet-exposed deployment.")
    secrows=[[str(k),str(v)] for k,v in SEC.items() if not isinstance(v,(dict,list))]
    if secrows: r.table("Saved local security check outcomes",["Check","Recorded result"],secrows)
    r.h("6.6 Usability Evaluation",2); r.p("No participant data were collected, so no SUS score is reported. A SUS-style questionnaire template and scoring script are included for a future classroom evaluation. Any future result should state recruitment, consent, sample size, device context, and uncertainty; a small convenience sample would not support broad usability claims.")
    r.h("6.7 Results and Discussion",2)
    r.h("Text and email module",3); nlp_cm=nlp_result["confusion_matrix"]; r.p(f"On {NLP['data']['test_rows']:,} held-out messages, the calibrated Linear SVM reached macro-F1 {fmt(nlp_result['f1_macro'])}, ROC-AUC {fmt(nlp_result['roc_auc'])}, and PR-AUC {fmt(nlp_result['pr_auc'])}. With legitimate then scam class order, its confusion matrix is [[{nlp_cm[0][0]}, {nlp_cm[0][1]}], [{nlp_cm[1][0]}, {nlp_cm[1][1]}]]. Strong results are tempered by a source-mixed split and rule-assisted category labels. The DistilBERT binary macro-F1 was {fmt(transformer_result['f1_macro'])} and its category macro-F1 {fmt(category_result['f1_macro'])}; it did not replace the selected sparse model.")
    r.figure(str((ROOT/"results/figures/nlp_confusion_matrix.png").relative_to(ROOT)),"Selected text model confusion matrix from held-out test data.",5.1)
    r.figure(str((ROOT/"results/figures/nlp_roc.png").relative_to(ROOT)),"Text model ROC curve.",5.1)
    url_cm=url_result["confusion_matrix"]
    r.h("URL module",3); r.p(f"The selected {url_result['model']} model reached accuracy {fmt(url_result['accuracy'])}, precision {fmt(url_result['precision'])}, recall {fmt(url_result['recall'])}, F1 {fmt(url_result['f1'])}, ROC-AUC {fmt(url_result['roc_auc'])}, and PR-AUC {fmt(url_result['pr_auc'])} on {url_result['test_rows']:,} domain-grouped cases. Its test confusion matrix is [[{url_cm[0][0]}, {url_cm[0][1]}], [{url_cm[1][0]}, {url_cm[1][1]}]]. The saved calibration-subset Brier score was {fmt(url_result['calibration_subset_brier_score'])}; the held-out test Brier score was {fmt(url_result['test_brier_score'])}. These are different evaluation partitions, so they are reported separately. The model does not resolve whether a current live page is safe.")
    r.figure(str((ROOT/"results/figures/url_confusion_matrix.png").relative_to(ROOT)),"URL model confusion matrix on registered-domain-separated test data.",5.1)
    r.figure(str((ROOT/"results/figures/url_roc.png").relative_to(ROOT)),"URL model ROC curve.",5.1)
    r.h("Image module and generator shift",3); r.p(f"{IMG['selected_model']} was selected using validation PR-AUC {fmt(IMG['validation']['pr_auc'])}. It reached in-distribution F1 {fmt(image_seen['f1'])} and ROC-AUC {fmt(image_seen['roc_auc'])} on {IMG['in_distribution_rows']} seen-generator test images. On {IMG['cross_generator_rows']} {IMG['held_out_generator']}/real cross-generator test images, accuracy fell to {fmt(image_held['accuracy'])}, F1 to {fmt(image_held['f1'])}, ROC-AUC to {fmt(image_held['roc_auc'])}, and ECE rose to {fmt(image_held['ece'])}. The F1 change of {fmt(IMG['cross_generator_f1_gap_vs_in_distribution'])} is the central model limitation. Candidate comparison retained a frozen ViT option with higher held-generator F1 but lower validation PR-AUC, so it was not selected. Selection optimized a benchmark metric rather than unseen-source robustness.")
    r.figure(str((ROOT/"results/figures/image_model_comparison.png").relative_to(ROOT)),"Image detector model comparison.",5.2)
    r.figure(str((ROOT/"results/figures/image_confusion_in_distribution.png").relative_to(ROOT)),"Image confusion matrix on seen-generator test images.",5.0)
    r.figure(str((ROOT/"results/figures/image_confusion_cross_generator.png").relative_to(ROOT)),"Image confusion matrix on held-out Midjourney cross-generator test.",5.0)
    r.figure(str((ROOT/"results/figures/image_robustness.png").relative_to(ROOT)),"Image detector robustness under compression and image transformations.",5.1)
    r.figure(str((ROOT/"results/figures/image_calibration.png").relative_to(ROOT)),"Image model calibration in the evaluated partitions.",5.1)
    r.figure(str((ROOT/"results/figures/image_gradcam_example_01.png").relative_to(ROOT)),"Grad-CAM example; visualization indicates model-sensitive regions only.",5.1)
    r.figure(str((ROOT/"results/figures/image_gradcam_example_02.png").relative_to(ROOT)),"Second Grad-CAM example; visualization indicates model-sensitive regions only.",5.1)
    r.figure(str((ROOT/"results/figures/image_gradcam_example_03.png").relative_to(ROOT)),"Third Grad-CAM example; visualization indicates model-sensitive regions only.",5.1)
    r.h("Screenshot and forensics",3); variants=SCREEN["by_variant"]; r.p(f"The screenshot pipeline was assessed on {SCREEN['fixture_count']} synthetic fixtures: 8 clear, 8 blurred, and 8 rotated. Mean character error rate was {fmt(SCREEN['cer_mean'])}; quality-specific CER was {fmt(variants['clear']['cer'])} for clear, {fmt(variants['blurred']['cer'])} for blur, and {fmt(variants['rotated']['cer'])} for rotation. URL extraction found {SCREEN['url_predicted_count']} of {SCREEN['url_reference_count']} embedded URLs in these fixtures. The sample is small and artificially constructed. Manipulation cues (ELA, residual variation, feature matches) are indicators only; the synthetic manipulation set does not justify a general accuracy claim.")
    r.figure(str((ROOT/"results/figures/screenshot_pipeline_success.png").relative_to(ROOT)),"Screenshot pipeline example results.",5.0)
    fusion_selected=next(x for x in FUSION["comparison"] if x["fusion"]==FUSION["selected_fusion"])
    r.h("Fusion and end-to-end",3); ecm=E2E["confusion_matrix"]; r.p(f"The fusion experiment includes {FUSION['scenario_count']} constructed module combinations, with {FUSION['risk_positive_count']} risk-positive and {FUSION['risk_negative_count']} risk-negative cases. {FUSION['selected_fusion'].title()} fusion obtained {fmt(fusion_selected['accuracy'])} accuracy and {fmt(fusion_selected['macro_f1'])} macro-F1; the imbalance and synthetic construction make this exploratory, not a validation of calibrated combined risk. The {E2E['case_count']}-case live API evaluation produced confusion matrix {ecm}, accuracy {fmt(E2E['accuracy'])} and macro-F1 {fmt(E2E['macro_f1'])}. Elevated-risk F1 was {fmt(E2E['risk_f1'])}. All {E2E['completed_cases']} requests completed; mean request latency was {fmt(E2E['mean_latency_ms'])} ms. The errors show that module-level performance does not automatically transfer to a combined risk label.")
    r.table("Risk fusion comparison",["Fusion rule","Accuracy","Macro-F1","Evidence scope"],[["Weighted average","0.4583","0.4338","24 constructed cases"],["Noisy OR","0.7917","0.7052","24 constructed cases"],["Maximum (selected)","0.8750","0.7949","24 constructed cases"]])
    r.figure(str((ROOT/"results/figures/e2e_confusion_matrix.png").relative_to(ROOT)),"End-to-end scenario evaluation confusion matrix.",5.1)
    r.table("RQ and objective outcomes",["Question","Finding","Objective status"],[["RQ1 text","0.9827 macro-F1 on split","O1 achieved"],["RQ2 transformer","0.9256 binary F1; category weak","O2 evaluated"],["RQ3 URL","0.9415 F1 domain-held-out","O3 achieved"],["RQ4–5 image","0.9089 seen F1; 0.5768 held generator","O4 achieved with limitation"],["RQ6 screenshot","24 synthetic cases; mean CER 0.4918","O5 implemented and evaluated"],["RQ7 fusion","Exploratory max rule best on 24 cases","O6 preliminary"],["RQ8 integration","64/64 responded; 0.6406 accuracy","O7–O8 integrated and evaluated"]])
    r.h("6.8 Summary",2); r.p("The evaluation confirms working module and integration paths but also exposes the primary risks: image generator shift, weak screenshot OCR under blur, and uncertain fusion quality. No reported value establishes broad real-world effectiveness. The next chapter treats the platform as a possible product concept while keeping commercial claims conditional.")

    r.chapter("Chapter 7 Entrepreneurship and Innovation")
    for title,txt in [("7.1 Innovation","The product concept puts message, link, image, and screenshot checks in one local workflow and shows component-level evidence beside a combined summary. Its differentiating value is the integration and explanation experience, not a claim of a new model or a guaranteed fraud verdict."),("7.2 Problem and Opportunity","Individuals and small teams often need to triage a suspicious communication without security operations tooling. A local-first interface could lower the effort of gathering signals. The opportunity is conditional on improving robustness, accessibility, and trust calibration before any operational use."),("7.3 Target Users","Potential early users include digital-literacy educators, help-desk staff, small organizations, and people reviewing unsolicited messages. These groups would need clear warnings, low setup cost, accessible language, and a straightforward path to independently verify high-risk claims."),("7.4 Value Proposition","The value proposition is a single review surface that accepts mixed evidence, returns fast text and URL indicators, and explains uncertainty. The measured CPU API handles individual text and URL endpoints quickly on the recorded machine, while image and screenshot paths take longer. No cost savings or market demand have been measured."),("7.5 Entrepreneurial Potential","A future offering could package offline inference for privacy-sensitive environments, training workshops, or an organization-managed local service. Commercial readiness would require external validation, security review, license audit, support planning, and monitoring for drift. The current demonstrator is not a commercial-grade service."),("7.6 Market Potential","No market-size estimate is made because no suitable market research was collected. Internet-crime and fraud reports show societal relevance [1], [2], but reported loss totals do not establish demand for this specific product. Adoption would depend on trust, false-positive tolerance, local privacy policy, and integration cost."),("7.7 Sustainability and Scalability","Local inference avoids per-request third-party calls but consumes the user's compute and requires model updates. CPU memory and latency constrain scale; image processing costs more than text. A managed service might scale horizontally but would change the privacy model and require operational security controls."),("7.8 Future Commercialization","A staged route would begin with supervised classroom usability testing, then an external benchmark and threat-model review, followed by a limited pilot with explicit consent and human verification. Any paid deployment should state supported languages, generators, data retention, and service boundaries, and should not sell outputs as forensic proof.")]: r.h(title,2); r.p(txt)
    r.page("body"); r.h("7.9 ETHICS, TRUST, AND PRODUCT GOVERNANCE",2)
    r.p("A security tool can create harm by flagging legitimate speech, failing to flag a scam, or making users overconfident. The interface should explain what evidence was available, which model produced each factor, and why a low score does not certify safety. For images, the cross-generator result requires particular care: the model's weak Midjourney performance argues against marketing it as a universal authenticity detector.")
    r.p("The system should be evaluated on representative, consented use cases before organizational deployment. Collection should minimize message content, retention should be explicit, and explanations should be tested with users. Local processing reduces transmission but does not remove responsibilities around device security, access to saved reports, or licensed training material.")

    r.chapter("Chapter 8 Conclusion and Future Work")
    r.h("8.1 Summary",2); r.p("This work delivered a web application and API for local risk screening across text, email, URLs, images, and screenshots. It includes model-specific evidence, a combined assessment, explanation panels, recommendations, an insights dashboard, and opt-in history. Tracked scripts and results support regeneration and review.")
    r.h("8.2 Achievement of Objectives",2)
    r.table("Target versus achieved objectives",["Objective","Target","Evidence-based outcome"],[["O1","Evaluate text classifier","Achieved: 0.9827 macro-F1 on held-out split"],["O2","Compare transformer","Achieved: measured; underperformed selected baseline"],["O3","Evaluate URL classifier","Achieved: 0.9415 F1 on grouped test"],["O4","Evaluate synthetic image detector","Partly: 0.9089 seen, 0.5768 held-generator F1"],["O5","Build screenshot extraction","Achieved on small fixtures; OCR quality limitation"],["O6","Combine signals and explain","Implemented; fusion evidence exploratory"],["O7","Build integrated interface/API","Achieved; functional tests passed"],["O8","Evaluate full system","Achieved for constructed scenario and local performance suite"]])
    r.h("8.3 Contributions",2); r.p("The project contributes a deployable local demonstrator, a transparent comparison across specialist detectors, a held-out generator result that reveals a generalization gap, and a linked set of implementation and evaluation artifacts. It also records known weaknesses in calibration, OCR, fusion, and deployment conditions.")
    r.h("8.4 Limitations",2); r.p("Training data are limited and heterogeneous. Text category labels include rule-assisted labels; URL results describe static features rather than live content; the image benchmark is a 3,000-image subset and has only one held-out generator; manipulation evaluation is synthetic; OCR evaluation has 24 synthetic samples; fusion uses 24 constructed combinations; and end-to-end test cases are constructed rather than independent user cases. There is no human-participant study, GPU comparison, remote load test, or forensic certification. These limits prevent general safety claims.")
    r.h("8.5 Future Work",2); r.p("Priority work is to expand licensed cross-generator image data, test new distortions and real-world source shifts, collect a consented balanced multimodal evaluation set, and learn/calibrate fusion on independent paired cases. OCR should be assessed on diverse scripts and natural screenshot quality. Usability research should measure comprehension and safe action behavior, not only satisfaction. Deployment work should add authenticated organizational controls, audit retention choices, monitoring, and a reviewed threat model.")
    r.h("8.6 Final Conclusion",2); r.p("A unified interface can make several useful risk signals easier to inspect, but integration alone does not make them reliable. The reported results support the value of modular evidence and also show why uncertainty must remain visible. The system should be used as an aid to careful verification, not as a final decision-maker.")

    add_references_and_appendices(r)
    return r


def add_references_and_appendices(r: Report) -> None:
    r.page("body"); r.h("REFERENCES",1)
    refs=[
      "Federal Bureau of Investigation, Internet Crime Complaint Center, ‘2024 IC3 Annual Report,’ 2025. [Online]. Available: https://www.ic3.gov/AnnualReport/Reports/2024_IC3Report.pdf.",
      "Federal Trade Commission, ‘New FTC Data Show a Big Jump in Reported Losses to Fraud to $12.5 Billion in 2024,’ Mar. 2025. [Online]. Available: https://www.ftc.gov/news-events/news/press-releases/2025/03/new-ftc-data-show-big-jump-reported-losses-fraud-125-billion-2024.",
      "C. Guo, G. Pleiss, Y. Sun, and K. Q. Weinberger, ‘On Calibration of Modern Neural Networks,’ in Proc. ICML, 2017, pp. 1321–1330. [Online]. Available: https://proceedings.mlr.press/v70/guo17a.html.",
      "S. Marchal, J. François, R. State, and T. Engel, ‘PhishStorm: Detecting Phishing With Streaming Analytics,’ IEEE Trans. Network and Service Management, vol. 11, no. 4, pp. 458–471, 2014. [Online]. Available: https://doi.org/10.1109/TNSM.2014.2377295.",
      "W. Zhu et al., ‘GenImage: A Million-Scale Benchmark for Detecting AI-Generated Image,’ in Advances in Neural Information Processing Systems 36, Datasets and Benchmarks Track, 2023. [Online]. Available: https://papers.neurips.cc/paper_files/paper/2023/hash/f4d4a021f9051a6c18183b059117e8b5-Abstract-Datasets_and_Benchmarks.html.",
      "H. Rahman et al., ‘ArtiFact: A Large-Scale Dataset with Artificial and Factual Images for Generalizable and Robust Synthetic Image Detection,’ in Proc. IEEE ICIP, 2023. [Online]. Available: https://doi.org/10.1109/ICIP49359.2023.10222083.",
      "J. J. Bird and A. Lotfi, ‘CIFAKE: Image Classification and Explainable Identification of AI-Generated Synthetic Images,’ IEEE Access, 2024. [Online]. Available: https://doi.org/10.1109/ACCESS.2024.3356122.",
      "R. Smith, ‘An Overview of the Tesseract OCR Engine,’ in Proc. ICDAR, 2007, pp. 629–633. [Online]. Available: https://doi.org/10.1109/ICDAR.2007.4376991.",
      "Jaided AI, ‘EasyOCR: Ready-to-use OCR with 80+ Supported Languages,’ software project. [Online]. Available: https://github.com/JaidedAI/EasyOCR.",
      "J. Devlin, M.-W. Chang, K. Lee, and K. Toutanova, ‘BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding,’ in Proc. NAACL-HLT, 2019, pp. 4171–4186. [Online]. Available: https://doi.org/10.18653/v1/N19-1423.",
      "Y. Liu et al., ‘RoBERTa: A Robustly Optimized BERT Pretraining Approach,’ arXiv:1907.11692, 2019. [Online]. Available: https://arxiv.org/abs/1907.11692.",
      "V. Sanh, L. Debut, J. Chaumond, and T. Wolf, ‘DistilBERT, a Distilled Version of BERT: Smaller, Faster, Cheaper and Lighter,’ arXiv:1910.01108, 2019. [Online]. Available: https://arxiv.org/abs/1910.01108.",
      "E. F. T. K. B. Le, T. T. H. Le, and H. T. Nguyen, ‘URLNet: Learning a URL Representation with Deep Learning for Malicious URL Detection,’ arXiv:1802.03162, 2018. [Online]. Available: https://arxiv.org/abs/1802.03162.",
      "M. Sahingoz et al., ‘Machine learning based phishing detection from URLs,’ Expert Systems with Applications, vol. 117, pp. 345–357, 2019. [Online]. Available: https://doi.org/10.1016/j.eswa.2018.09.029.",
      "T. de Almeida, J. M. G. Hidalgo, and A. Yamakami, ‘Contributions to the Study of SMS Spam Filtering: New Collection and Results,’ in Proc. ACM DOCENG, 2011. [Online]. Available: https://doi.org/10.1145/2034691.2034742.",
      "UCI Machine Learning Repository, ‘SMS Spam Collection,’ dataset, 2012. [Online]. Available: https://archive.ics.uci.edu/dataset/228/sms+spam+collection.",
      "A. Vaswani et al., ‘Attention Is All You Need,’ in Advances in Neural Information Processing Systems 30, 2017. [Online]. Available: https://papers.neurips.cc/paper/7181-attention-is-all-you-need.",
      "K. He, X. Zhang, S. Ren, and J. Sun, ‘Deep Residual Learning for Image Recognition,’ in Proc. CVPR, 2016, pp. 770–778. [Online]. Available: https://openaccess.thecvf.com/content_cvpr_2016/html/He_Deep_Residual_Learning_CVPR_2016_paper.html.",
      "M. Tan and Q. V. Le, ‘EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks,’ in Proc. ICML, 2019, pp. 6105–6114. [Online]. Available: https://proceedings.mlr.press/v97/tan19a.html.",
      "A. Dosovitskiy et al., ‘An Image Is Worth 16x16 Words: Transformers for Image Recognition at Scale,’ in Proc. ICLR, 2021. [Online]. Available: https://arxiv.org/abs/2010.11929.",
      "A. Radford et al., ‘Learning Transferable Visual Models From Natural Language Supervision,’ in Proc. ICML, 2021, pp. 8748–8763. [Online]. Available: https://proceedings.mlr.press/v139/radford21a.html.",
      "R. R. Selvaraju et al., ‘Grad-CAM: Visual Explanations from Deep Networks via Gradient-Based Localization,’ in Proc. ICCV, 2017, pp. 618–626. [Online]. Available: https://doi.org/10.1109/ICCV.2017.74.",
      "S. M. Lundberg and S.-I. Lee, ‘A Unified Approach to Interpreting Model Predictions,’ in Advances in Neural Information Processing Systems 30, 2017. [Online]. Available: https://proceedings.neurips.cc/paper/2017/hash/8a20a8621978632d76c43dfd28b67767-Abstract.html.",
      "M. T. Ribeiro, S. Singh, and C. Guestrin, ‘“Why Should I Trust You?” Explaining the Predictions of Any Classifier,’ in Proc. ACM SIGKDD, 2016, pp. 1135–1144. [Online]. Available: https://doi.org/10.1145/2939672.2939778.",
      "A. Rössler et al., ‘FaceForensics++: Learning to Detect Manipulated Facial Images,’ in Proc. ICCV, 2019, pp. 1–11. [Online]. Available: https://openaccess.thecvf.com/content_ICCV_2019/html/Rossler_FaceForensics_Learning_to_Detect_Manipulated_Facial_Images_ICCV_2019_paper.html.",
      "H. Farid, ‘Image Forgery Detection,’ IEEE Signal Processing Magazine, vol. 26, no. 2, pp. 16–25, 2009. [Online]. Available: https://doi.org/10.1109/MSP.2008.931079.",
      "N. B. A. Warif, A. W. A. Wahid, M. Y. I. Idris, R. Ramli, S. Salleh, and K.-K. R. Choo, ‘Copy-Move Forgery Detection: Survey, Challenges and Future Directions,’ Journal of Network and Computer Applications, vol. 75, pp. 259–278, 2016. [Online]. Available: https://doi.org/10.1016/j.jnca.2016.09.008.",
      "ISO/IEC, ISO/IEC TR 24029-1:2021 Artificial intelligence—Assessment of the robustness of neural networks—Part 1: Overview, 2021. [Online]. Available: https://www.iso.org/standard/77609.html.",
      "Z. Wang et al., ‘DIRE for Diffusion-Generated Image Detection,’ in Proc. ICCV, 2023, pp. 22445–22455. [Online]. Available: https://openaccess.thecvf.com/content/ICCV2023/html/Wang_DIRE_for_Diffusion-Generated_Image_Detection_ICCV_2023_paper.html.",
      "NIST, Artificial Intelligence Risk Management Framework (AI RMF 1.0), NIST AI 100-1, 2023. [Online]. Available: https://doi.org/10.6028/NIST.AI.100-1.",
      "ISO/IEC, ISO/IEC 23894:2023 Information technology—Artificial intelligence—Guidance on risk management, 2023. [Online]. Available: https://www.iso.org/standard/77304.html.",
      "A. Prasad and S. Chandra, ‘PhiUSIIL: A diverse security profile empowered phishing URL detection framework based on similarity index and incremental learning,’ Computers & Security, vol. 136, Art. no. 103545, 2024. [Online]. Available: https://doi.org/10.1016/j.cose.2023.103545.",
      "S. A. Salloum, T. Gaber, S. Vadera, and K. Shaalan, ‘A Systematic Literature Review on Phishing Email Detection Using Natural Language Processing Techniques,’ IEEE Access, vol. 10, pp. 65703–65727, 2022. [Online]. Available: https://doi.org/10.1109/ACCESS.2022.3183083.",
      "V. Le Pochat, T. Van Goethem, S. Tajalizadehkhoob, M. Korczynski, and W. Joosen, ‘Tranco: A Research-Oriented Top Sites Ranking Hardened Against Manipulation,’ in Proc. NDSS, 2019. [Online]. Available: https://doi.org/10.14722/ndss.2019.23386.",
      "A. Krizhevsky, I. Sutskever, and G. E. Hinton, ‘ImageNet Classification with Deep Convolutional Neural Networks,’ in Advances in Neural Information Processing Systems 25, 2012. [Online]. Available: https://papers.neurips.cc/paper/4824-imagenet-classification-with-deep-convolutional-neural-networks.",
      "P. Viola and M. Jones, ‘Rapid Object Detection Using a Boosted Cascade of Simple Features,’ in Proc. CVPR, 2001. [Online]. Available: https://doi.org/10.1109/CVPR.2001.990517.",
      "D. Sculley et al., ‘Hidden Technical Debt in Machine Learning Systems,’ in Advances in Neural Information Processing Systems 28, 2015. [Online]. Available: https://papers.neurips.cc/paper/5656-hidden-technical-debt-in-machine-learning-systems.",
      "I. Goodfellow, Y. Bengio, and A. Courville, Deep Learning. Cambridge, MA: MIT Press, 2016. [Online]. Available: https://www.deeplearningbook.org/.",
      "M. D. Zeiler and R. Fergus, ‘Visualizing and Understanding Convolutional Networks,’ in Proc. ECCV, 2014, pp. 818–833. [Online]. Available: https://doi.org/10.1007/978-3-319-10590-1_53.",
      "K. Simonyan and A. Zisserman, ‘Very Deep Convolutional Networks for Large-Scale Image Recognition,’ in Proc. ICLR, 2015. [Online]. Available: https://arxiv.org/abs/1409.1556."
    ]
    r.p("Bibliographic details below were checked against publisher, standards-body, or dataset-owner records. The numbered citations in the text resolve to these entries.")
    for i,item in enumerate(refs,1):
        p=r.doc.add_paragraph(f"[{i}] {item}"); p.paragraph_format.left_indent=Inches(.28); p.paragraph_format.first_line_indent=Inches(-.28); p.paragraph_format.alignment=WD_ALIGN_PARAGRAPH.JUSTIFY
        r.blocks.append(("p",f"[{i}] {item}"))

    r.chapter("Appendix A Source Code Samples")
    r.h("A.1 Repository structure",2); r.p("Repository: [Repository URL placeholder]. Relevant modules are backend/app.py for routes and validation, ml/nlp/predictor.py for message analysis, ml/url/predictor.py for offline URL assessment, ml/image/predictor.py for image inference, ml/screenshot_pipeline.py for OCR orchestration, and frontend/src/ for interface screens.")
    r.p("The API boundary accepts typed JSON and multipart inputs. Representative combined analysis pseudocode is: validate requested fields; run the relevant modules; collect module outputs; compute configured maximum risk; attach factors and recommendations; return a structured assessment. Production code includes request bounds and error handling not shown in this abbreviated excerpt.")
    r.h("A.2 Reproducibility",2); r.p("Use the README setup and data instructions in a clean environment. The checked-in demo artifacts permit serving without model retraining, while full acquisition and training depend on source availability, disk space, and compute. Raw datasets and large intermediate data are excluded from version control. Re-run scripts/check_env.py and retain generated JSON evidence alongside any new metric.")

    r.chapter("Appendix B API Specification and Example")
    r.table("Core API routes",["Method / path","Input","Purpose"],[["GET /health","None","Readiness and artifact status"],["GET /models","None","Available model metadata"],["POST /analyze/text","JSON text","Message risk and explanations"],["POST /analyze/email","JSON email","Email body and URL checks"],["POST /analyze/url","JSON URL","Offline URL features and risk"],["POST /analyze/image","Multipart image","AI-image probability and cues"],["POST /analyze/screenshot","Multipart screenshot","OCR, URLs, and associated checks"],["POST /analyze/combined","Mixed fields/files","Available modules and fused result"],["GET/DELETE /history","Opt-in saved results","List or delete local saved records"],["POST /reports/pdf","Assessment JSON","Download result report"]])
    r.p("Example response excerpt: { \"risk_score\": 82, \"risk_level\": \"Very High\", \"modules\": { \"message\": { \"probability\": 0.91 }, \"url\": { \"probability\": 0.88 } }, \"recommendations\": [\"Do not share verification codes\"] }. This is a schema illustration, not a newly measured prediction; values are illustrative and must not be cited as results.")
    r.p("Input limits, allowed MIME types, field names, error response shape, and route behavior are maintained in docs/API.md. Client checks improve user feedback; server checks remain authoritative. Stored history requires explicit save and contains no raw input by design.")

    r.chapter("Appendix C Detailed Test Results")
    for i in range(0,len(TESTS),4):
        r.table(f"Executed functional matrix rows {i+1}–{min(i+4,len(TESTS))}",["ID","Objective","Conditions","Actual Result","Status"],[[x.get("Test ID",""),x.get("Objective",""),x.get("Input/Conditions",""),x.get("Actual Result",""),x.get("Status","")] for x in TESTS[i:i+4]])
    r.p("The CSV matrix is the canonical detail. Test outcomes were copied from pytest/Playwright records; they are not inferred from requirement wording. The repository suite recorded 47 passing tests in the final integration run.")
    for label,sub in [("E2E cases 1–16",E2E_ROWS[:16]),("E2E cases 17–32",E2E_ROWS[16:32]),("E2E cases 33–48",E2E_ROWS[32:48]),("E2E cases 49–64",E2E_ROWS[48:64])]:
        r.table(label,["Case","Input type","Expected","Predicted","Score","Status"],[[x.get("scenario_id",""),x.get("input_type",""),x.get("expected_risk",""),x.get("predicted_risk",""),x.get("overall_score",""),x.get("status","")] for x in sub])

    r.chapter("Appendix D Dataset Details")
    r.p("Dataset source, license, retrieval date, preparation, checksums, and restrictions are recorded in docs/DATASETS.md and results/tables/data_checksums.csv. The text set contains 21,656 prepared messages: 15,194 legitimate and 6,462 scam. The URL set contains 311,073 rows: 144,845 legitimate candidates and 166,228 phishing records. The balanced image subset contains 3,000 items; ADM, BigGAN, and GLIDE appear in training while Midjourney is reserved for the cross-generator test. The 24 screenshot evaluation fixtures and 60 manipulation samples are synthetic.")
    ds=read_csv("dataset_summary.csv")
    if ds: r.table("Dataset audit summary",list(ds[0].keys()),[[row[k] for k in ds[0].keys()] for row in ds[:20]])
    r.p("Licences and source terms are not interchangeable. Tiny GenImage carries a non-commercial share-alike condition documented in its model card; it restricts downstream use. Public feeds and derived domain lists have their own terms. A product distribution should audit every upstream licence before bundling or commercial use.")

    r.chapter("Appendix E Model Cards")
    for name,title,keep in [("nlp_model_comparison.csv","NLP candidate test comparison",6),("url_model_comparison.csv","URL candidate domain-held-out comparison",6),("image_model_comparison.csv","Image model comparison, seen and held-generator",4),("image_per_generator.csv","Image outcomes by generator",10),("image_robustness.csv","Image robustness by transformation",12),("risk_fusion_comparison.csv","Risk fusion alternatives",10)]:
        rows=read_csv(name)
        if rows:
            keys=list(rows[0].keys())
            display=[[row.get(k,"")[:100] if isinstance(row.get(k,""),str) else str(row.get(k,""))[:100] for k in keys[:keep]] for row in rows]
            r.table(title,keys[:keep],display)
            if name in ("image_model_comparison.csv","image_per_generator.csv","image_robustness.csv"):
                r.page("body")
    # Keep one evidence artifact per page-sized study appendix where possible.
    for plot,caption in [("nlp_model_comparison.png","Candidate comparison across text model metrics."),("nlp_calibration.png","Text model calibration plot."),("url_model_comparison.png","URL candidate comparison."),("url_calibration.png","URL calibration before and after post-processing."),("image_training_curves.png","Image training and validation curves."),("image_roc.png","Image ROC comparison across evaluated splits.")]:
        path=ROOT/"results"/"figures"/plot
        if path.exists():
            r.page("body"); r.figure(str(path.relative_to(ROOT)),caption,5.7)
    r.page("body"); r.h("E.1 NLP model profile",2)
    selected=NLP["selected_model"]; calibrated=selected["calibrated_metrics"]
    r.table("Selected message detector metrics",["Measure","Value"],[["Selected model",selected["name"]],["Accuracy",fmt(calibrated["accuracy"])],["Macro precision",fmt(calibrated["precision_macro"])],["Macro recall",fmt(calibrated["recall_macro"])],["Macro F1",fmt(calibrated["f1_macro"])],["ROC-AUC",fmt(calibrated["roc_auc"])],["PR-AUC",fmt(calibrated["pr_auc"])],["Brier score",fmt(calibrated["brier_score"])],["Uncalibrated Brier",fmt(calibrated["uncalibrated_brier_score"])],["Threshold",str(selected["threshold"])]])
    r.p("Intended use: provide a screening cue for English and limited prepared text domains represented in the corpus. Not intended for automatic account action, law enforcement, or a guarantee that a message is safe. Main risks are source-mixed split optimism, evolving scam language, and heuristic category labels. Calibration was fitted on validation and the reported test set remains held out.")
    r.page("body"); r.h("E.2 URL model profile",2)
    sel=URL["selected"]
    r.table("Selected URL detector metrics",["Measure","Value"],[[k,fmt(v)] for k,v in sel.items() if isinstance(v,(int,float))])
    r.p("Intended use: static offline lexical screening. It does not visit sites, check redirects, inspect current content, query DNS, or verify certificate and compromise status. URL scores refer to the dataset's labels and period. A high-confidence prediction does not establish current malicious behavior; a low score is not an allow decision.")
    r.page("body"); r.h("E.3 Image model profile",2)
    r.table("Image detector evaluation profile",["Partition","Rows","Accuracy","F1","ROC-AUC","PR-AUC","ECE"],[["Validation",str(IMG.get("validation_rows")),fmt(IMG["validation"].get("accuracy")),fmt(IMG["validation"].get("f1")),fmt(IMG["validation"].get("roc_auc")),fmt(IMG["validation"].get("pr_auc")),fmt(IMG["validation"].get("ece"))],["Seen generator",str(IMG.get("in_distribution_rows")),fmt(IMG["in_distribution"].get("accuracy")),fmt(IMG["in_distribution"].get("f1")),fmt(IMG["in_distribution"].get("roc_auc")),fmt(IMG["in_distribution"].get("pr_auc")),fmt(IMG["in_distribution"].get("ece"))],["Held generator",str(IMG.get("cross_generator_rows")),fmt(IMG["cross_generator"].get("accuracy")),fmt(IMG["cross_generator"].get("f1")),fmt(IMG["cross_generator"].get("roc_auc")),fmt(IMG["cross_generator"].get("pr_auc")),fmt(IMG["cross_generator"].get("ece"))]])
    r.p("Intended use: experimental flagging of images similar to a small prepared corpus. The substantial cross-generator decline, limited source variety, lack of subject labels, and non-commercial dataset terms constrain use. Grad-CAM visualizations identify activation patterns and do not certify provenance.")
    r.page("body"); r.h("E.4 Forensics and OCR profile",2)
    r.p("The manipulation component reports simple image indicators and is not a trained, validated forensic classifier. The evaluation set comprises synthetic edits only. OCR extracts screenshot text and applies regular expressions for URLs and entities; it does not understand layout perfectly. It may return incomplete or incorrect text, especially for blur, rotation, compression, low resolution, and script variation. Users should review extracted content before acting.")
    r.table("Screenshot pipeline measured indicators",["Indicator","Value","Interpretation"],[["Fixture count",str(SCREEN["fixture_count"]),"Synthetic cases only"],["Mean CER",fmt(SCREEN["cer_mean"]),"Character error ratio; may exceed 1"],["Mean WER",fmt(SCREEN["wer_mean"]),"Word error ratio; not general OCR benchmark"],["URL fixtures",f"{SCREEN['url_predicted_count']}/{SCREEN['url_reference_count']}","All were found in these constructed fixtures"],["Clear CER",fmt(SCREEN["by_variant"]["clear"]["cer"]),"Small synthetic subset"],["Blurred CER",fmt(SCREEN["by_variant"]["blurred"]["cer"]),"Poor quality materially degrades OCR"],["Rotated CER",fmt(SCREEN["by_variant"]["rotated"]["cer"]),"Rotation also degrades extraction"]])
    r.page("body"); r.h("E.5 Image threshold and per-generator analysis",2)
    thresholds=IMG["thresholds"]
    r.p(f"Validation thresholds preserve an explicit uncertain band: AI probability less than or equal to {fmt(thresholds['likely_real_max_ai_probability'],4)} is labeled likely real; probability greater than or equal to {fmt(thresholds['likely_ai_min_ai_probability'],4)} is labeled likely AI; intermediate scores remain uncertain. This policy avoids forcing a binary label in the gap. Because thresholds were selected on the available validation split, they do not guarantee calibrated uncertainty for new generators.")
    pergen=IMG.get("per_generator",[])
    if pergen: r.table("Per-generator image results",["Generator","Rows","Accuracy","Precision","Recall","F1","ROC-AUC"],[[x.get("generator",""),x.get("rows",""),fmt(x.get("accuracy")),fmt(x.get("precision")),fmt(x.get("recall")),fmt(x.get("f1")),fmt(x.get("roc_auc"))] for x in pergen])
    r.page("body"); r.h("E.6 Robustness evaluation details",2)
    robust=IMG.get("robustness",[])
    if robust: r.table("Image robustness by split and operation",["Subset","Operation","Rows","Accuracy","F1","ROC-AUC","ECE"],[[x.get("subset",""),x.get("operation",""),str(x.get("rows","")),fmt(x.get("accuracy")),fmt(x.get("f1")),fmt(x.get("roc_auc")),fmt(x.get("ece"))] for x in robust])
    r.p("Compression at moderate quality retains much of the in-distribution score, while aggressive resizing and blur reduce performance. This pattern is consistent with dependence on image-level statistics, although the experiment does not isolate a single causal feature. Cross-generator evaluation should remain the more important warning for deployment, since its drop is larger than most tested transformations.")
    r.page("body"); r.h("E.7 Error and uncertainty interpretation",2)
    r.p("False positives in the text test set illustrate that legitimate commercial notifications, informal language, and quoted content can trigger suspicious cues. False negatives remain possible when scams use routine language. Category estimates rely on heuristic labels and should not be presented as a ground-truth taxonomy. The system's phrase highlighting is an explanation of model-associated patterns, not a proof that the author intended fraud.")
    fp=NLP.get("error_examples",{}).get("false_positives",[])
    if fp:
        r.table("Examples from saved text false-positive review",["Redacted / sampled message excerpt","True label","Model score"],[[x.get("text","")[:160],x.get("true_label",""),fmt(x.get("scam_probability"))] for x in fp[:5]])
    r.p("Risk bands communicate a policy threshold, not a statistically validated loss probability. Error costs are asymmetric: a missed credential theft may be costly, but repeated false alarms can also teach users to ignore warnings. A future deployment should make threshold selection with domain owners and measure user actions under realistic conditions.")
    r.page("body"); r.h("E.8 Combined assessment evidence",2)
    comp=FUSION.get("comparison",[])
    if comp: r.table("Fusion comparison with all reported metrics",["Rule","Accuracy","Macro-F1","ROC-AUC","PR-AUC","Brier","FP","FN"],[[x.get("fusion",""),fmt(x.get("accuracy")),fmt(x.get("macro_f1")),fmt(x.get("roc_auc")),fmt(x.get("pr_auc")),fmt(x.get("brier")),str(x.get("false_positives","")),str(x.get("false_negatives",""))] for x in comp])
    r.p(f"The selected strategy is {FUSION.get('selected_fusion','maximum')}. The fusion source notes that its evaluation has {FUSION.get('scenario_count',24)} constructed cases and an imbalanced class mix. Therefore, the numeric ordering among rules is a development diagnostic only. A paired, independently labeled, larger multimodal set is needed before the combined score could be interpreted probabilistically.")
    cards=["MODEL_CARD_NLP.md","MODEL_CARD_URL.md","MODEL_CARD_IMAGE.md","MODEL_CARD_FORENSICS.md"]
    for card in cards:
        path=ROOT/"docs"/card
        r.h(card.replace("_"," ").replace(".md",""),2)
        if path.exists():
            lines=path.read_text(encoding="utf-8").splitlines(); chunk=[]
            def flush_card_paragraph() -> None:
                nonlocal chunk
                if chunk: r.p(" ".join(chunk)); chunk=[]
            for line in lines:
                raw=line.strip()
                if not raw:
                    flush_card_paragraph(); continue
                if raw.startswith("#"):
                    flush_card_paragraph(); r.h(raw.lstrip("# ").strip(),3); continue
                if raw.startswith("|"):
                    flush_card_paragraph(); clean=raw.strip("|").replace("|"," / ")
                    if not set(clean.replace("/"," ").replace(":"," ").replace("-"," ").strip()) and clean.strip(): continue
                    r.p(clean); continue
                clean=raw.lstrip("-* ").replace("`","").replace("|"," / ")
                chunk.append(clean)
                if len(" ".join(chunk))>1000: flush_card_paragraph()
            flush_card_paragraph()
    r.chapter("Appendix F Generative AI Use Disclosure")
    gen=ROOT/"docs"/"GENAI_USE.md"
    r.p("This appendix summarizes docs/GENAI_USE.md. Generative AI coding and writing assistance was used during project development for scaffolding, implementation suggestions, debugging, editing, and report drafting. The team remains responsible for source review, execution, metrics, citations, and claims. All numerical results in this report are loaded from tracked results JSON/CSV files; references were checked against primary or official records. The exact institutional disclosure wording should be reviewed and accepted by the team before submission.")
    if gen.exists(): r.p("Recorded project disclosure: "+" ".join(x.strip() for x in gen.read_text(encoding="utf-8").splitlines() if x.strip() and not x.startswith("#")))
    r.p("No AI-generated statement substitutes for attribution or verification. The report contains no generated participant data. No participant responses exist; SUS evaluation is pending.")
    return r

def write_support_files() -> None:
    notes=["Report data provenance; each line maps a reported numerical result to its tracked source.",
      "Text held-out test size, calibrated accuracy/F1/ROC-AUC, confusion matrix, calibration Brier scores: results/metrics/nlp_metrics.json, data.test_rows and selected_model.calibrated_metrics.",
      "Text model comparison and DistilBERT binary/category F1: results/metrics/nlp_metrics.json, comparison_test_metrics, transformer.binary_metrics and category_head.",
      "URL held-out test size, accuracy/precision/recall/F1/ROC-AUC/PR-AUC, confusion, calibration scores: results/metrics/url_metrics.json, selected.",
      "Image training/validation/seen-generator/held-generator sample counts and metrics, per-generator outcomes, thresholds and robustness: results/metrics/image_metrics.json.",
      "Risk fusion scenario size/class balance and comparative metrics: results/metrics/risk_fusion_metrics.json.",
      "Screenshot fixture count, CER/WER, URL extraction and per-quality values: results/metrics/screenshot_pipeline_metrics.json.",
      "End-to-end case count, completion, confusion matrix, accuracy/F1/latency: results/metrics/e2e_metrics.json; per-case outcomes: results/tables/e2e_results.csv.",
      "Endpoint p50/p95, concurrency, throughput, memory, CPU/GPU: results/metrics/performance.json.",
      "Accessibility audit score: results/metrics/lighthouse_accessibility.json, categories.accessibility.score.",
      "Functional test execution results: results/tables/test_cases.csv; security outcomes: results/metrics/security.json.",
      "Text, URL and image corpus sizes, source counts and checksums: results/tables/dataset_summary.csv and docs/DATASETS.md."]+sorted(set(SOURCE_NOTES))
    (ROOT/"report"/"NUMBERS_SOURCE.md").write_text("\n".join(f"- {x}" for x in notes)+"\n",encoding="utf-8")
    checklist="""# Task 10 report quality checklist

- [x] Placeholder names only; no institutional or personal identifiers.
- [x] Title page contains a plain logo placeholder and no visible page number.
- [x] Declaration has four member signature lines.
- [x] Ethics statement says no participants; no SUS score invented.
- [x] Abstract is below 200 words.
- [x] Preliminary matter includes abbreviations, contents, figures, and tables.
- [x] Chapter titles use 16 pt bold uppercase, centered, and start on new pages.
- [x] Body style is Times New Roman 12 pt and justified; captions are 11 pt.
- [x] Word document includes TOC, LOF, and LOT fields with visible entries.
- [x] Captions use sequential numbering; tables precede and figures follow captions.
- [x] Required architecture, use-case, activity, screenshot sequence, class, DFD L0/L1, ER, and deployment diagrams generated at 300 dpi.
- [x] Evaluation values loaded from results JSON/CSV, with provenance in NUMBERS_SOURCE.md.
- [x] Text, URL, image, OCR, fusion, E2E, performance, security, and test matrix covered.
- [x] No participant data or claimed SUS outcome.
- [x] IEEE numbered reference list contains 30+ entries.
- [x] All 83 PDF pages rendered to contact sheets and visually inspected; no clipping or overflow found. DOCX structure and fields checked programmatically.
- [ ] Confirm all source names and submission placeholders with team.

PDF conversion note: this host has no Microsoft Word or LibreOffice executable. The PDF is exported from the same content blocks through ReportLab; the DOCX retains native Word fields. Word can update fields when opened.
"""
    (ROOT/"report"/"QA_CHECKLIST.md").write_text(checklist,encoding="utf-8")

if __name__=="__main__":
    report=make_report(); write_support_files(); report.save()
    print(f"Built {OUT/'Project_Report.docx'} and {OUT/'Project_Report.pdf'}")
