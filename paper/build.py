import subprocess,re,json,copy
from docx import Document
from docx.shared import Pt,Inches,RGBColor,Emu
from docx.enum.text import WD_ALIGN_PARAGRAPH as AL,WD_TAB_ALIGNMENT as TA,WD_COLOR_INDEX
from docx.enum.style import WD_STYLE_TYPE
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml.ns import qn
from docx.oxml import OxmlElement as OE
subprocess.run('pandoc -o ref.docx --print-default-data-file reference.docx',shell=True,check=True)
d=Document('ref.docx'); s=d.styles; F='Times New Roman'
def st(n,size=11,bold=None,italic=None,b=0,a=6,al=None,ls=1.5,keep=None,base=None):
    try: x=s[n]
    except KeyError: x=s.add_style(n,WD_STYLE_TYPE.PARAGRAPH); x.base_style=s[base or 'Normal']
    x.font.name=F; x.font.size=Pt(size); x.font.color.rgb=RGBColor(0,0,0); x.font.bold=bold; x.font.italic=italic
    rp=x.element.get_or_add_rPr(); rf=rp.find(qn('w:rFonts'))
    for k in list(rf.attrib): del rf.attrib[k]
    for k in ('ascii','hAnsi','cs','eastAsia'): rf.set(qn('w:'+k),F)
    p=x.paragraph_format; p.space_before=Pt(b); p.space_after=Pt(a); p.line_spacing=ls
    if al is not None: p.alignment=al
    if keep is not None: p.keep_with_next=keep
    return x
J=AL.JUSTIFY
st('Normal'); st('Body Text',al=J); st('First Paragraph',al=J); st('Compact',a=3,al=J)
st('Heading 1',14,True,False,16,6,AL.LEFT,1.1,True); st('Heading 2',12,True,False,12,4,AL.LEFT,1.1,True); st('Heading 3',11,True,True,8,4,AL.LEFT,1.1,True)
st('Title',18,True,False,0,12,AL.LEFT,1.1); st('Author',12,True,False,0,6,AL.LEFT,1.15); st('Affil',9.5,a=2,al=AL.LEFT,ls=1.1); st('AbsHead',12,True,b=12,a=4,keep=True)
st('TableCap',10,b=10,a=4,al=AL.LEFT,ls=1.1,keep=True); st('FigCap',10,b=2,a=12,al=AL.LEFT,ls=1.1); st('Eq',b=4,a=8,ls=1.1); st('Refs',9.5,a=3,al=AL.LEFT,ls=1.1); st('Cell',9,a=0,al=AL.LEFT,ls=1.05)
sec=d.sections[0]; sec.page_width,sec.page_height=Inches(8.27),Inches(11.69)
for k in ('left_margin','right_margin','top_margin','bottom_margin'): setattr(sec,k,Inches(1))
d.save('ref.docx')
subprocess.run('pandoc ms.md -f markdown+pipe_tables+tex_math_dollars-implicit_figures-citations -o raw.docx --reference-doc=ref.docx -N',shell=True,check=True)
d=Document('raw.docx'); body=d.element.body; W=Emu(d.sections[0].page_width-d.sections[0].left_margin-d.sections[0].right_margin)
# equations: tab, inline maths, tab, number
for p in list(d.paragraphs):
    t=p.text
    if 'QTABQ' in t:
        for r in p.runs:
            if 'QTABQ' in r.text:
                parts=r.text.split('QTABQ'); r.text=''
                for i,x in enumerate(parts):
                    if i: r._r.append(OE('w:tab'))
                    if x: e=OE('w:t'); e.text=x; r._r.append(e)
        p.paragraph_format.tab_stops.add_tab_stop(W//2,TA.CENTER); p.paragraph_format.tab_stops.add_tab_stop(W,TA.RIGHT)
    if 'QHLQ' in t:
        on=False
        for r in list(p.runs):
            segs=re.split(r'(QHLQ|QEHLQ)',r.text)
            if len(segs)==1:
                if on: r.font.highlight_color=WD_COLOR_INDEX.YELLOW
                continue
            prev=r._r
            for x in segs:
                if x=='QHLQ': on=True
                elif x=='QEHLQ': on=False
                elif x:
                    n=copy.deepcopy(r._r); [n.remove(c) for c in n.findall(qn('w:t'))]; e=OE('w:t'); e.text=x; e.set(qn('xml:space'),'preserve'); n.append(e); prev.addnext(n); prev=n
                    if on:
                        rp=n.find(qn('w:rPr')); 
                        if rp is None: rp=OE('w:rPr'); n.insert(0,rp)
                        h=OE('w:highlight'); h.set(qn('w:val'),'yellow'); rp.append(h)
            r._r.getparent().remove(r._r)
    if p._p.findall('.//'+qn('w:drawing')): p.alignment=AL.CENTER; p.paragraph_format.keep_with_next=True; p.paragraph_format.space_before=Pt(8)
# tables
def bord(c,**k):
    tp=c._tc.get_or_add_tcPr(); b=tp.find(qn('w:tcBorders'))
    if b is None: b=OE('w:tcBorders'); tp.append(b)
    for e,sz in k.items(): x=OE('w:'+e); x.set(qn('w:val'),'single'); x.set(qn('w:sz'),str(sz)); x.set(qn('w:color'),'000000'); b.append(x)
WID={('Absent class',6):[1.2,.9,.9,1.15,.72,1.4],('Training',7):[1.85,.75,.7,.7,.7,.7,.87],('Limit',4):[1.2,1.7,1.7,1.67],('Objects',5):[1.0,1.55,1.65,1.0,1.07],('Objects',10):[.62,1.05,.55,.55,.7,.6,.65,.5,.55,.5],('Measure',7):[1.35,1.35,.7,.7,.7,.735,.735],('Training images',7):[1.95,.7,.9,.7,.68,.67,.67],('Study',4):[1.55,1.7,1.65,1.37],('Class',6):[1.25,.8,.8,.8,1.5,1.12],('Symbol',2):[1.4,4.87],('Encoder',5):None,('Input',7):[1.75,1.0,.8,.7,.68,.67,.67],('Method',6):[1.6,1.0,.95,.95,.95,.82],('Method',7):[1.95,.85,.75,.7,.7,.66,.66],('Compared with',5):[2.1,.95,1.5,.75,.97],('Class',8):[1.05,.65,.8,.74,.74,.8,.75,.74],('Encoder',6):[1.42,.95,.95,.95,1.0,1.0],('Encoder',4):[1.6,1.6,1.4,1.67],('Change',5):[1.87,1.1,1.1,1.1,1.1],('Target',9):[.55,.75,.78,.68,.62,.62,.65,.72,.9],('Classifier',10):[1.0,.55,.55,.62,.55,.55,.62,.55,.64,.64],('Reader',6):[1.75,1.1,1.25,.75,.72,.7],('Alteration',4):[1.95,2.35,.95,1.02],('Configuration',5):[1.6,1.25,1.15,1.17,1.1],('Step',2):[.6,5.67],('Lot',10):[.42,.58,.52,.55,.55,.55,.57,1.05,.63,.85],('Component',2):[1.5,4.77],('Item',2):[3.2,3.07]}
def wid(t):
    h=[c.text for c in t.rows[0].cells]; w=WID.get((h[0],len(h)))
    if w is None: n=len(h); w=[1.55]+[(6.27-1.55)/(n-1)]*(n-1)
    return w
for t in d.tables:
    head=t.rows[0].cells[0].text; ws=wid(t); t.alignment=WD_TABLE_ALIGNMENT.CENTER; t.autofit=False
    tp=t._tbl.tblPr; x=tp.find(qn('w:tblW')); 
    if x is None: x=OE('w:tblW'); tp.append(x)
    x.set(qn('w:type'),'dxa'); x.set(qn('w:w'),str(int(sum(ws)*1440)))
    for g,w in zip(t._tbl.tblGrid.findall(qn('w:gridCol')),ws): g.set(qn('w:w'),str(int(w*1440)))
    small=len(ws)>=7
    for i,r in enumerate(t.rows):
        trp=r._tr.get_or_add_trPr(); trp.append(OE('w:cantSplit'))
        for c,w in zip(r.cells,ws):
            c.width=Inches(w)
            for p in c.paragraphs:
                a=p.alignment; p.style=d.styles['Cell']; p.alignment=a; p.paragraph_format.space_before=Pt(2); p.paragraph_format.space_after=Pt(2)
                if len(t.rows)<16 and i<len(t.rows)-1: p.paragraph_format.keep_with_next=True
                for q in p.runs:
                    if small: q.font.size=Pt(8 if len(ws)>=9 else 8.5)
                    if i==0: q.font.bold=True
            if i==0: bord(c,top=10,bottom=6)
            if i==len(t.rows)-1: bord(c,bottom=10)
    n=t._tbl.getnext()
    if n is not None and n.tag==qn('w:p'):
        from docx.text.paragraph import Paragraph
        q=Paragraph(n,d); q.paragraph_format.space_before=Pt(max(10,(q.style.paragraph_format.space_before or Pt(0)).pt))
# numbered headings: drop pandoc tab char number style
sp=d.sections[0]._sectPr; ln=OE('w:lnNumType'); ln.set(qn('w:countBy'),'5'); ln.set(qn('w:restart'),'continuous')
pass
f=d.sections[0].footer.paragraphs[0]; f.alignment=AL.CENTER
for ty,tx in(('begin',0),(0,'PAGE'),('end',0)):
    r=f.add_run()
    if ty: e=OE('w:fldChar'); e.set(qn('w:fldCharType'),ty)
    else: e=OE('w:instrText'); e.text=tx
    r._r.append(e)
alts={'1':'Flow diagram of the KernelSage framework','2':'Photographs of example kernels of four classes','3':'Scatter plots of crop width and height per class','4':'Crops with and without neighbouring kernels','5':'Bar chart of accuracy on altered inputs','6':'Accuracy with intervals for nine methods','7':'Two confusion matrices','8':'Calibration curves','9':'Dot plot of accuracy under image changes','10':'Occlusion maps for eight objects','11':'Coverage and referral rates','12':'Accuracy against number of labelled kernels','13':'Real and generated kernel images','14':'Stacked bars of lot decisions','15':'Accuracy of language model and models','16':'Photographs of misclassified objects','17':'Bar chart of detected report alterations','18':'Training curves','19':'Curves of acceptance probability','21':'Bar charts of recall and referral for unseen kernels','20':'Contact sheet of twenty numbered objects'}
fm=json.load(open('figmap.json')); inv={v:k for k,v in fm.items()}
for i,e in enumerate(body.iter(qn('wp:docPr')),1): e.set('descr',alts[inv[str(i)]]); e.set('name',f'Fig{i}')
m='{http://schemas.openxmlformats.org/officeDocument/2006/math}'
for rp in body.iter(m+'rPr'):
    a,b_=rp.find(m+'scr'),rp.find(m+'sty')
    if a is not None and b_ is not None: rp.remove(b_); a.addnext(b_)
for rp in body.iter(m+'rPr'):
    if rp.find(m+'nor') is not None:
        for e in rp.findall(m+'sty'): rp.remove(e)
for pp in body.iter(qn('w:pPr')):
    e=pp.find(qn('w:pStyle'))
    if e is not None: pp.remove(e); pp.insert(0,e)
for q in body.iter(m+'dPr'):
    a,e=q.find(m+'sepChr'),q.find(m+'endChr')
    if a is not None and e is not None: q.remove(a); e.addprevious(a)
for t in body.iter(qn('w:tbl')):
    for r in t.iter(m+'r'):
        w=r.find(qn('w:rPr'))
        if w is None:
            w=OE('w:rPr'); f_=OE('w:rFonts'); f_.set(qn('w:ascii'),'Cambria Math'); f_.set(qn('w:hAnsi'),'Cambria Math'); w.append(f_)
            h=r.find(m+'rPr'); h.addnext(w) if h is not None else r.insert(0,w)
        z_=OE('w:sz'); z_.set(qn('w:val'),'18'); w.append(z_)
for e in d.part.numbering_part.element.iter(qn('w:nsid')): e.set(qn('w:val'),e.get(qn('w:val')).zfill(8))
SO=['name','aliases','basedOn','next','link','autoRedefine','hidden','uiPriority','semiHidden','unhideWhenUsed','qFormat','locked','personal','personalCompose','personalReply','rsid','pPr','rPr','tblPr','trPr','tcPr','tblStylePr']
PO=['pStyle','keepNext','keepLines','pageBreakBefore','framePr','widowControl','numPr','suppressLineNumbers','pBdr','shd','tabs','suppressAutoHyphens','kinsoku','wordWrap','overflowPunct','topLinePunct','autoSpaceDE','autoSpaceDN','bidi','adjustRightInd','snapToGrid','spacing','ind','contextualSpacing','mirrorIndents','suppressOverlap','jc','textDirection','textAlignment','textboxTightWrap','outlineLvl','divId','cnfStyle','rPr','sectPr','pPrChange']
def srt(e,o):
    k=sorted(list(e),key=lambda c:o.index(c.tag.split('}')[1]) if c.tag.split('}')[1] in o else 99); [e.remove(c) for c in list(e)]; [e.append(c) for c in k]
se=d.styles.element
for e in se.iter(qn('w:style')): srt(e,SO)
for e in list(se.iter(qn('w:pPr')))+list(body.iter(qn('w:pPr'))): srt(e,PO)
for e in se.iter(qn('w:rPr')): e.text=None
for z in list(d.settings.element):
    if z.tag.split('}')[1] in ('doNotTrackMoves','stylePaneFormatFilter'): d.settings.element.remove(z)
for z in d.settings.element.findall(qn('w:proofState')): d.settings.element.remove(z)
g=d.sections[0]; g.gutter=0; g.header_distance=Inches(.5); g.footer_distance=Inches(.5)
for z in d.settings.element.findall(qn('w:embedSystemFonts')): d.settings.element.remove(z)
for q in body.iter(m+'mcPr'):
    c_=q.find(m+'count')
    if c_ is not None: q.remove(c_); q.insert(0,c_)
cs=d.settings.element.find(qn('w:clrSchemeMapping')); tf=d.settings.element.find(qn('w:themeFontLang'))
if cs is not None and tf is not None: d.settings.element.remove(cs); tf.addnext(cs)
for z in d.settings.element.findall(qn('w:zoom')): d.settings.element.remove(z)
for z in list(d.settings.element):
    if z.tag.split('}')[1] in ('defaultTabStop','drawingGridHorizontalSpacing','drawingGridVerticalSpacing','displayHorizontalDrawingGridEvery','displayVerticalDrawingGridEvery','characterSpacingControl','savePreviewPicture'): d.settings.element.remove(z)
for e in se.iter(qn('w:tcPr')):
    v=e.find(qn('w:vAlign'))
    if v is not None: e.remove(v); e.append(v)
for e in se.iter(qn('w:rPr')):
    for q in e: q.tail=None
c=d.core_properties; c.title='KernelSage manuscript'; c.author='Jankatti SK'
d.save('KernelSage_Maize_Manuscript.docx')
