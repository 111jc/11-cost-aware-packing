"""Render both final files with Poppler and check page content, fonts and reference labels."""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
try:
    import pymupdf as fitz
except ImportError:
    local=Path(os.environ.get("LOCALAPPDATA","."))/"codex-math-tools/typesetting"
    if local.exists():sys.path.append(str(local))
    import pymupdf as fitz
from PIL import Image,ImageOps,ImageDraw

def inspect(out):
    base=out/"tmp/pdfs";base.mkdir(parents=True,exist_ok=True)
    summaries={}
    for lang in ("en","zh"):
        src=out/"paper"/f"paper_{lang}.pdf"; target=base/lang; target.mkdir(exist_ok=True)
        for old_page in target.glob("page-*.png"):
            old_page.unlink()
        subprocess.run(["pdftoppm","-r","125","-png",str(src),str(target/"page")],check=True)
        pages=sorted(target.glob("page-*.png"))
        doc=fitz.open(src);assert len(pages)==len(doc)>1
        summary=[];thumbs=[]
        for i,page in enumerate(doc):
            text=page.get_text()
            assert len(text)>100 and "\ufffd" not in text and "??" not in text
            words=page.get_text("words")
            assert not [w for w in words if w[0]<5 or w[2]>page.rect.width-5 or w[1]<3 or w[3]>page.rect.height-3]
            pic=Image.open(pages[i]).convert("RGB")
            thumb=pic.copy();thumb.thumbnail((490,640))
            thumbs.append(thumb)
            summary.append(dict(page=i+1,characters=len(text),width_pt=page.rect.width,height_pt=page.rect.height,
                text_bbox=[round(min(w[0] for w in words),1),round(min(w[1] for w in words),1),
                           round(max(w[2] for w in words),1),round(max(w[3] for w in words),1)],
                bitmap=pages[i].name))
        full="\n".join(p.get_text() for p in doc)
        if lang=="zh": assert all(q in full for q in ("结论","参考文献","校准"))
        else: assert all(q in full.upper() for q in ("CONCLUSION","REFERENCES","CALIBRATION"))
        assert "401.3" in full and "366.8" in full
        sheet=Image.new("RGB",(max(t.width for t in thumbs)*len(thumbs),max(t.height for t in thumbs)),(232,232,232))
        for i,t in enumerate(thumbs): sheet.paste(t,(i*max(z.width for z in thumbs),0))
        sheet.save(base/f"contact_{lang}.png")
        (target/"extracted.txt").write_text(full,encoding="utf-8")
        summaries[lang]=dict(pages=summary,fonts=sorted({f[3] for page in doc for f in page.get_fonts()}))
    (out/"logs/pdf-inspection.json").write_text(json.dumps(summaries,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print({k:len(v["pages"]) for k,v in summaries.items()})
if __name__=="__main__":inspect(Path(sys.argv[1]).resolve() if len(sys.argv)>1 else ROOT)
