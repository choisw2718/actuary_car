"""Render the Korean Markdown report with ReportLab 4.4.9, Pillow and Malgun Gothic."""
from pathlib import Path
import re
import os
from itertools import groupby
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.pagesizes import A4
from reportlab.pdfbase import pdfmetrics as fm
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.colors import HexColor
from PIL import Image

BASE=Path(__file__).resolve().parents[1]/'reports'
MD=BASE/'ml-pricing-results.md'
W,H=A4
X=39
WIDTH=W-2*X
for alias,filename in [('K','malgun.ttf'),('KB','malgunbd.ttf')]:
    fm.registerFont(TTFont(alias,str(Path(os.environ['WINDIR'])/'Fonts'/filename)))
os.environ.setdefault("SOURCE_DATE_EPOCH",str(int(MD.stat().st_mtime)))
C=Canvas(str(MD.with_suffix('.pdf')),pagesize=A4,pageCompression=1)
C.setTitle('자동차보험 순보험료 예측과 대형손해 | Project 3')
C.setAuthor('Project 3')
C.setSubject('LightGBM 및 신경망과 전통 계리 모형의 검증 결과')
C.setCreator('Project 3 / render_report.py')
INK='#102F48'
GREEN='#006D66'
GRAY='#496477'
TEXT='#213F51'
ROW='#F0F5F7'
WHITE='#FFFFFF'
LIGHT='#E1F4EF'
BAR='#CDDFE4'

def rect(x,y,w,h,color):
    C.setFillColor(HexColor(color))
    C.rect(x,H-y-h,w,h,stroke=0,fill=1)

def text(x,y,s,size=10,font='K',color=TEXT,align='left'):
    C.setFillColor(HexColor(color))
    C.setFont(font,size)
    (C.drawString if align=='left' else C.drawRightString)(x,H-y,s)

def clean(s):
    return s.replace('**','').replace(chr(96),'')

def paragraph(s,y,font_size,space,box=False):
    x=X+(13 if box else 0)
    maxwid=WIDTH-2*(x-X)
    lines=[]
    current=[]
    length=0
    for i,part in enumerate(s.split('**')):
        font='KB' if i%2 else 'K'
        for word in re.findall(r'\s+|\S+',part):
            w=fm.stringWidth(word,font,font_size)
            if length+w>maxwid and current:
                lines.append(current)
                length=0
                current=[]
            if not current and word.isspace():
                continue
            current.append((word,font,w))
            length+=w
    lines.append(current)
    lead=font_size*1.58
    if box:
        rect(X,y,WIDTH,lead*len(lines)+17,LIGHT)
        rect(X,y,3,lead*len(lines)+17,GREEN)
        y+=8
    for line in lines:
        left=x
        for font,run in groupby(line,key=lambda x:x[1]):
            words=''.join(t[0] for t in run)
            text(left,y+font_size,words,font_size,font,INK if font=='KB' else TEXT)
            left+=fm.stringWidth(words,font,font_size)
        y+=lead
    return y+space+(9 if box else 0)

def table(block,y,factor):
    rows=[[s.strip() for s in line.strip('|').split('|')] for line in block.splitlines()]
    align=rows.pop(1)
    sz=9.1*factor
    while True:
        need=[max(fm.stringWidth(clean(cell),'KB',sz) for cell in col)+13 for col in zip(*rows)]
        if sum(need)<=WIDTH:break
        sz-=.1
    assert sz>7.4
    widths=[i+(WIDTH-sum(need))/len(need) for i in need]
    for i,row in enumerate(rows):
        highlight='**' in row[0]
        h=(22 if not i else 20)*factor
        rect(X,y,WIDTH,h,INK if not i else LIGHT if highlight else ROW if i%2 else WHITE)
        x=X
        for j,cell in enumerate(row):
            r=align[j].endswith(':')
            text(x+widths[j]-6 if r else x+6,y+h/2+sz*.34,clean(cell),sz,
                 'KB' if not i or highlight else 'K',WHITE if not i else GREEN if highlight else TEXT,
                 'right' if r else 'left')
            x+=widths[j]
        y+=h
    rect(X,y,WIDTH,.7,BAR)
    return y+10*factor

parts=re.split(r'\n\n(?=## \d+\.)',MD.read_text(encoding='utf8').strip())
sections=[parts[0]+'\n\n'+parts[1]]+parts[2:]
tags=['주요 결론','표본과 설계','모형별 비교','오차 분해','대형손해','집단별 보정','변수 해석','판단과 검증']
sources=['model_comparison.csv   /   paired_differences.csv','input_audit.json   /   inner_search.csv   /   selection.json',
         'model_comparison.csv   /   paired_differences.csv','report-breakdown.csv   /   frequency_severity_gap.csv',
         'large_loss_stress.csv   /   tail_contributions.csv','holdout_cells.csv   /   report-breakdown.csv',
         'permutation_importance.csv   /   partial_dependence.csv','validation.json   /   seed_dispersion.csv   /   protocol.md']
assert len(sections)==8
for number,section in enumerate(sections,1):
    tag=tags[number-1]
    C.bookmarkPage('p'+str(number))
    C.addOutlineEntry(tag,'p'+str(number))
    rect(X,25,4,12,GREEN)
    text(X+10,35,'PROJECT  03     /     자동차보험 순보험료 연구',9,'KB',GREEN)
    text(W-X,35,tag,9,'KB',GRAY,'right')
    rect(X,46,WIDTH,.7,BAR)
    f=[1.05,1.075,1.05,1.04,1.06,1.06,1,1.025][number-1]
    y=62
    for b in section.split('\n\n'):
        if b.startswith('# '):
            text(X,y+23,b[2:],25,'KB',INK)
            y+=34
        elif b.startswith('Project 3'):
            text(X,y+10,b,10.2,'K',GRAY)
            y+=25
        elif b.startswith('> '):
            y=paragraph(b[2:],y,10.6*f,12*f,True)
        elif b.startswith('## '):
            t=b[3:].split('. ',1)[1]
            if number==1:
                text(X,y+13,t,14,'KB',GREEN)
                y+=23
            else:
                text(X,y+19,f'{number:02}',19,'KB',GREEN)
                text(X+37,y+19,t,19,'KB',INK)
                y+=38
        elif b.startswith('### '):
            y+=5*f
            text(X,y+12*f,b[4:],12.4*f,'KB',GREEN)
            y+=22*f
        elif b.startswith('!['):
            pic=BASE/b.split('](')[-1][:-1]
            with Image.open(pic) as im:
                ih=WIDTH*im.height/im.width
            C.drawImage(str(pic),X,H-y-ih,width=WIDTH,height=ih)
            y+=ih+6*f
        elif b.startswith('|'):
            y=table(b,y,f)
        elif b.startswith('['):
            continue
        else:
            y=paragraph(b,y,10.35*f,9*f)
    if y>785:
        raise ValueError(f"Page {number} exceeds the printable area")
    rect(X,791,WIDTH,.7,BAR)
    text(X,809,'근거   '+sources[number-1],8,'K',GRAY)
    text(W-X,809,f'{number:02}   /   08',9,'KB',GREEN,'right')
    C.showPage()
C.save()
