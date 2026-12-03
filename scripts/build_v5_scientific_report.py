#!/usr/bin/env python3
"""Build the AIESI-ready V5 research report from saved V5 experiment artifacts."""
from pathlib import Path
import json, os, sys, math, hashlib, textwrap
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.calibration import calibration_curve
from docx import Document
from docx.shared import Cm, Pt, Inches, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

ROOT=Path(__file__).resolve().parents[1]
R=ROOT/'reports/revision_v5_execution'
EXP=ROOT/'reports/experiments/repeated_nested_cv'
CONF=R/'conformal'
FIG=R/'figures_v5'
FIG.mkdir(parents=True,exist_ok=True)
OUT=ROOT/'submission'
OUT.mkdir(exist_ok=True)
DOCX=OUT/'Y_te_v2_AIESI_2027_Bao_cao_thuc_nghiem_V5.docx'
PDF=OUT/'Y_te_v2_AIESI_2027_Bao_cao_thuc_nghiem_V5.pdf'
TASKS=[
 ('cardio','Cardio – Full','cardio_strict_v3'),
 ('cardio_screening','Cardio – Screening','cardio_screening_strict_v3'),
 ('diabetes','Diabetes – Full','diabetes_strict_v3'),
 ('diabetes_screening','Diabetes – Screening','diabetes_screening_strict_v3'),
 ('hypertension','Hypertension Kaggle','hypertension_strict_v3'),
 ('hypertension_nhanes_cdc','NHANES CDC 2009–2012','hypertension_nhanes_cdc_strict_v3'),
]

def readj(p): return json.loads(Path(p).read_text(encoding='utf-8'))
def fmt(x,n=3):
    try:
        if x is None or not np.isfinite(float(x)): return '—'
        return f'{float(x):.{n}f}'.replace('.',',')
    except Exception: return '—'
def pct(x,n=1): return fmt(float(x)*100,n)+'%'
def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()

# Load authoritative artifacts
nested={}
for task,label,tag in TASKS:
    nested[task]={
        'strict':readj(EXP/'quick_strict_v3'/task/'summary.json'),
        'legacy':readj(EXP/'quick'/task/'summary.json'),
        'group':readj(EXP/'quick_strict_v3_group_exact_feature_vector'/task/'summary.json'),
        'conformal':readj(CONF/tag/f'{tag}_split_conformal.json'),
        'locked':readj(CONF/tag/f'{tag}_locked_test_metrics.json'),
        'fair':pd.read_csv(CONF/tag/f'{tag}_fairness_locked_test.csv'),
        'robust':pd.read_csv(CONF/tag/f'{tag}_robustness_simulated.csv'),
        'pred':pd.read_csv(CONF/tag/f'{tag}_locked_test_predictions.csv'),
        'tag':tag,'label':label,
    }

nh_audit=readj(R/'NHANES_CDC_SOURCE_AUDIT_V1.json')
holm=readj(R/'MULTIPLICITY_HOLM_V5.json')
manifest=readj(R/'EXECUTION_MANIFEST_V5.json')

# ---------- Figures ----------
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.titlesize':11,'axes.labelsize':9,
                      'xtick.labelsize':8,'ytick.labelsize':8,'legend.fontsize':8,'figure.facecolor':'white',
                      'axes.facecolor':'white','savefig.facecolor':'white'})
NAVY='#173B57'; BLUE='#3977A8'; TEAL='#278A80'; ORANGE='#D17A42'; RED='#B54C4C'; GREY='#637381'; LIGHT='#E6EBF0'; GOLD='#B99139'
def savefig(fig,name):
    p=FIG/name; fig.savefig(p,dpi=260,bbox_inches='tight',pad_inches=.12); plt.close(fig); return p

# Fig 1 workflow
fig,ax=plt.subplots(figsize=(12.5,4.5)); ax.set_xlim(0,12.5); ax.set_ylim(0,4.5); ax.axis('off')
steps=[('01  NGUỒN DỮ LIỆU','Cardio • Diabetes • Hypertension\nNHANES CDC 2009–2012',NAVY),
       ('02  KIỂM TOÁN','Schema • Nhãn • Missingness\nProvenance • Duplicate • Leakage',TEAL),
       ('03  THIẾT KẾ CV','Legacy / Strict • Baselines\nRepeated Nested • Grouped CV',BLUE),
       ('04  ĐỘ TIN CẬY','Calibration • Conformal\nFairness • Robustness',ORANGE),
       ('05  BẰNG CHỨNG','SSOT • Hash • Split indices\nHolm • Claim–Evidence ledger',GOLD)]
xs=[.25,2.75,5.25,7.75,10.25]
for (title,body,col),x in zip(steps,xs):
    rect=plt.Rectangle((x,2.0),2.05,1.55,facecolor='white',edgecolor=col,linewidth=2)
    ax.add_patch(rect); ax.text(x+.12,3.25,title,fontsize=9.2,fontweight='bold',color=col,va='top')
    ax.text(x+.12,2.85,body,fontsize=8.2,va='top',linespacing=1.35,color='#263238')
for i in range(4): ax.annotate('',xy=(xs[i+1]-.08,2.77),xytext=(xs[i]+2.08,2.77),arrowprops=dict(arrowstyle='-|>',lw=1.5,color=GREY))
ax.text(6.25,4.13,'Y_te_v2 V5: TỪ NGUỒN DỮ LIỆU ĐẾN BẰNG CHỨNG KIỂM TOÁN',ha='center',fontsize=13,fontweight='bold',color=NAVY)
ax.text(6.25,.95,'Nguyên tắc: không coi dự báo là chẩn đoán • không coi SHAP là nhân quả • không gọi holdout nội bộ là ngoại kiểm',ha='center',fontsize=9,color=GREY)
fig1=savefig(fig,'fig01_workflow.png')

# Fig 2 NHANES source/sample flow
fig,ax=plt.subplots(figsize=(8.7,4.8))
labels=['Tệp gộp do người dùng cung cấp','Người trưởng thành MEC có ≥2 cặp đo BP hợp lệ','Locked test nội bộ strict_v3']
vals=[20293,11335,2267]
y=np.arange(3); colors=[NAVY,TEAL,ORANGE]
bars=ax.barh(y,vals,color=colors,height=.55)
ax.set_yticks(y,labels); ax.invert_yaxis(); ax.set_xlabel('Số người / bản ghi'); ax.set_title('Luồng mẫu NHANES CDC 2009–2012',loc='left',fontweight='bold',color=NAVY)
ax.grid(axis='x',color=LIGHT); ax.set_axisbelow(True); ax.spines[['top','right','left']].set_visible(False)
for b,v in zip(bars,vals): ax.text(v+300,b.get_y()+b.get_height()/2,f'{v:,}',va='center',fontweight='bold')
fig2=savefig(fig,'fig02_nhanes_flow.png')

# Fig 3 survey prevalence and endpoint sensitivity
pre=nh_audit['endpoint']['results']
rows=[('≥1 lần đo hợp lệ',pre['at_least_1_valid_reading']),('≥2 lần đo (chính)',pre['primary_at_least_2_valid_readings']),('≥3 lần đo',pre['sensitivity_3_valid_readings']),('Ngưỡng 140/90',pre['sensitivity_threshold_140_90'])]
fig,ax=plt.subplots(figsize=(8.8,4.4)); yy=np.arange(len(rows))
for i,(lab,d) in enumerate(rows):
    v=d['estimate']*100; lo=d['ci95_lower']*100; hi=d['ci95_upper']*100
    ax.errorbar(v,i,xerr=[[v-lo],[hi-v]],fmt='o',ms=7,color=TEAL if i<3 else ORANGE,capsize=4,lw=2)
    ax.text(hi+.3,i,f'{v:.2f}%  (95% CI {lo:.2f}–{hi:.2f})',va='center',fontsize=8.2)
ax.set_yticks(yy,[r[0] for r in rows]); ax.invert_yaxis(); ax.set_xlim(10,42); ax.set_xlabel('Tỷ lệ ước lượng có trọng số MEC4YR (%)')
ax.set_title('Độ nhạy của prevalence NHANES với định nghĩa endpoint',loc='left',fontweight='bold',color=NAVY)
ax.grid(axis='x',color=LIGHT); ax.set_axisbelow(True); ax.spines[['top','right','left']].set_visible(False)
fig3=savefig(fig,'fig03_nhanes_prevalence.png')

# Fig 4 strict Nested-CV AUC & NB CI
fig,ax=plt.subplots(figsize=(8.9,4.8)); ys=np.arange(len(TASKS))
for i,(task,label,tag) in enumerate(TASKS):
    m=nested[task]['strict']['nested_selected_model_metrics']['roc_auc']; v=m['mean_over_repeats_pooled']; lo=m['corrected_ci_lower']; hi=m['corrected_ci_upper']
    ax.errorbar(v,i,xerr=[[v-lo],[hi-v]],fmt='o',ms=7,color=TEAL if task!='hypertension' else RED,capsize=3,lw=1.8)
    ax.text(hi+.009,i,f'{v:.3f}',va='center',fontsize=8.4,fontweight='bold')
ax.axvline(.5,color=GREY,ls='--',lw=1,label='AUC = 0,50')
ax.set_yticks(ys,[x[1] for x in TASKS]); ax.invert_yaxis(); ax.set_xlim(.43,1.03); ax.set_xlabel('ROC-AUC (95% CI Nadeau–Bengio, xấp xỉ)')
ax.set_title('Strict V3: hiệu năng chọn mô hình trong outer folds',loc='left',fontweight='bold',color=NAVY)
ax.grid(axis='x',color=LIGHT); ax.set_axisbelow(True); ax.spines[['top','right','left']].set_visible(False); ax.legend(frameon=False,loc='lower right')
fig4=savefig(fig,'fig04_nested_auc.png')

# Fig 5 baseline/model same outer folds AUC
fig,ax=plt.subplots(figsize=(10.0,5.0)); x=np.arange(len(TASKS)); width=.19
models=[('AgeOnly_LR','Age-only',GREY),('AgeBMI_LR','Age+BMI',GOLD),('LogisticRegression','Logistic',BLUE),('LightGBM','LightGBM',TEAL)]
for j,(key,lab,col) in enumerate(models):
    v=[nested[t]['strict']['per_model_fold_metrics'][key]['roc_auc']['fold_level_mean'] for t,_,_ in TASKS]
    ax.bar(x+(j-1.5)*width,v,width,label=lab,color=col)
ax.set_xticks(x,[t[1].replace(' – ','\n') for t in TASKS],rotation=0)
ax.set_ylim(.42,1.02); ax.set_ylabel('ROC-AUC'); ax.set_title('Baseline và mô hình ML trên cùng outer folds (Strict V3)',loc='left',fontweight='bold',color=NAVY)
ax.grid(axis='y',color=LIGHT); ax.set_axisbelow(True); ax.spines[['top','right']].set_visible(False); ax.legend(frameon=False,ncol=4,loc='upper center')
fig5=savefig(fig,'fig05_baseline_comparison.png')

# Fig 6 group exact feature profile sensitivity
fig,ax=plt.subplots(figsize=(9.0,4.8)); x=np.arange(len(TASKS)); vals0=[]; vals1=[]
for task,lab,tag in TASKS:
    vals0.append(nested[task]['strict']['nested_selected_model_metrics']['roc_auc']['mean_over_repeats_pooled'])
    vals1.append(nested[task]['group']['nested_selected_model_metrics']['roc_auc']['mean_over_repeats_pooled'])
ax.plot(x,vals0,'o-',color=BLUE,label='Stratified CV (2 repeats)')
ax.plot(x,vals1,'s--',color=ORANGE,label='Exact-profile grouped (1 repeat)')
ax.set_xticks(x,['Cardio\nFull','Cardio\nScreening','Diabetes\nFull','Diabetes\nScreening','Hypertension\nKaggle','NHANES CDC\n2009–2012']); ax.set_ylim(.43,1.02); ax.set_ylabel('ROC-AUC')
ax.set_title('Sensitivity với việc giữ exact feature profile trong cùng fold',loc='left',fontweight='bold',color=NAVY)
ax.grid(axis='y',color=LIGHT); ax.set_axisbelow(True); ax.spines[['top','right']].set_visible(False); ax.legend(frameon=False)
fig6=savefig(fig,'fig06_grouped_sensitivity.png')

# Fig 7 conformal coverage and uncertainty
fig,ax=plt.subplots(figsize=(9.2,5.0)); yy=np.arange(len(TASKS))
for i,(task,label,tag) in enumerate(TASKS):
    c=nested[task]['conformal']['independent_test']; v=c['coverage']; lo,hi=c['coverage_clopper_pearson_95']
    ax.errorbar(v*100,i,xerr=[[(v-lo)*100],[(hi-v)*100]],fmt='o',ms=7,color=TEAL,capsize=3,lw=1.7)
    ax.text(hi*100+.25,i,f'cov {v*100:.1f}% • abstain {(c["frac_uncertain"]+c["frac_empty"])*100:.1f}%',va='center',fontsize=7.8)
ax.axvline(90,color=RED,ls='--',lw=1.3,label='Coverage mục tiêu 90%')
ax.set_yticks(yy,[x[1] for x in TASKS]); ax.invert_yaxis(); ax.set_xlim(86,103); ax.set_xlabel('Coverage trên locked test (%)')
ax.set_title('Split Conformal Strict V3: coverage và tỷ lệ abstain',loc='left',fontweight='bold',color=NAVY)
ax.grid(axis='x',color=LIGHT); ax.set_axisbelow(True); ax.spines[['top','right','left']].set_visible(False); ax.legend(frameon=False,loc='lower right')
fig7=savefig(fig,'fig07_conformal_coverage.png')

# Fig 8 calibration plots for same locked test sets
fig,axes=plt.subplots(2,3,figsize=(11,7.1),sharex=True,sharey=True)
for ax,(task,label,tag) in zip(axes.ravel(),TASKS):
    pred=nested[task]['pred']; y=pred['y_true'].to_numpy(); p=pred['p_positive'].to_numpy()
    frac,mean=calibration_curve(y,p,n_bins=10,strategy='quantile')
    ax.plot([0,1],[0,1],ls='--',color=GREY,lw=1)
    ax.plot(mean,frac,'o-',color=BLUE,ms=4,lw=1.6)
    ax.set_title(label,fontsize=9,fontweight='bold'); ax.grid(color=LIGHT,lw=.7)
    ax.set_xlim(0,1); ax.set_ylim(0,1)
for ax in axes[-1,:]: ax.set_xlabel('Xác suất dự báo trung bình')
for ax in axes[:,0]: ax.set_ylabel('Tỷ lệ biến cố quan sát')
fig.suptitle('Calibration trên locked test của sáu strict prediction sets',fontsize=12,fontweight='bold',color=NAVY,y=1.01)
fig8=savefig(fig,'fig08_calibration_locked.png')

# Fig 9 subgroup TPR spread by age/gender
fairrows=[]
for task,label,tag in TASKS:
    df=nested[task]['fair']
    for var,g in df.groupby('group_variable'):
        if len(g)>=2:
            tpr=pd.to_numeric(g['TPR'],errors='coerce').dropna()
            if len(tpr)>=2:
                fairrows.append((label,var,float(tpr.max()-tpr.min()),len(g),int(g['n'].sum())))
fig,ax=plt.subplots(figsize=(9.0,5.1))
# Plot only demographic groupings and their observed TPR ranges
plotrows=[r for r in fairrows if any(s in r[1].lower() for s in ['age','gender','sex'])]
if plotrows:
    labels=[f'{r[0]} • {r[1]}' for r in plotrows]
    vals=[100*r[2] for r in plotrows]
    yy=np.arange(len(vals)); bars=ax.barh(yy,vals,color=[RED if v>15 else ORANGE if v>8 else TEAL for v in vals])
    ax.set_yticks(yy,labels); ax.invert_yaxis(); ax.set_xlabel('Max–min TPR within subgroup definition (percentage points)')
    for b,v in zip(bars,vals): ax.text(v+.4,b.get_y()+b.get_height()/2,f'{v:.1f}',va='center',fontsize=8)
ax.set_title('Chênh lệch TPR quan sát theo các nhóm nhân khẩu học',loc='left',fontweight='bold',color=NAVY)
ax.grid(axis='x',color=LIGHT); ax.set_axisbelow(True); ax.spines[['top','right','left']].set_visible(False)
fig9=savefig(fig,'fig09_fairness_tpr_gap.png')

# Fig 10 robustness AUC drop at maximum simulated levels
fig,ax=plt.subplots(figsize=(9.1,4.9)); xx=np.arange(len(TASKS)); w=.34
for j,(ptype,plabel,col) in enumerate([('feature_missingness','MCAR missingness',ORANGE),('gaussian_noise_sd_fraction','Gaussian noise',BLUE)]):
    drops=[]
    for task,lab,tag in TASKS:
        df=nested[task]['robust']; z=df[df['perturbation']==ptype]
        if len(z):
            maxlev=z['level'].max(); auc=z[z['level']==maxlev]['roc_auc'].mean(); base=float(df[df['perturbation']=='none']['roc_auc'].mean())
            drops.append(base-auc)
        else: drops.append(np.nan)
    ax.bar(xx+(j-.5)*w,drops,w,label=plabel,color=col)
ax.axhline(0,color=GREY,lw=.8); ax.set_xticks(xx,[t[1].replace(' – ','\n') for t in TASKS]); ax.set_ylabel('Mức giảm ROC-AUC tại cường độ mô phỏng lớn nhất')
ax.set_title('Robustness: giảm hiệu năng dưới nhiễu mô phỏng',loc='left',fontweight='bold',color=NAVY)
ax.grid(axis='y',color=LIGHT); ax.set_axisbelow(True); ax.spines[['top','right']].set_visible(False); ax.legend(frameon=False)
fig10=savefig(fig,'fig10_robustness.png')

# ---------- Word helpers ----------
doc=Document(); sec=doc.sections[0]
sec.page_width=Cm(21); sec.page_height=Cm(29.7); sec.left_margin=Cm(3); sec.right_margin=Cm(2); sec.top_margin=Cm(2); sec.bottom_margin=Cm(2)
sec.header_distance=Cm(.9); sec.footer_distance=Cm(.9)
styles=doc.styles
normal=styles['Normal']; normal.font.name='Times New Roman'; normal._element.rPr.rFonts.set(qn('w:eastAsia'),'Times New Roman'); normal.font.size=Pt(13); normal.paragraph_format.line_spacing=1.12; normal.paragraph_format.space_after=Pt(4); normal.paragraph_format.alignment=WD_ALIGN_PARAGRAPH.JUSTIFY
for nm,size in [('Title',16),('Heading 1',14),('Heading 2',13),('Heading 3',12)]:
    st=styles[nm]; st.font.name='Times New Roman'; st._element.rPr.rFonts.set(qn('w:eastAsia'),'Times New Roman'); st.font.size=Pt(size); st.font.bold=True; st.font.color.rgb=RGBColor(23,59,87); st.paragraph_format.space_before=Pt(8); st.paragraph_format.space_after=Pt(4); st.paragraph_format.keep_with_next=True
# Header/footer
h=sec.header.paragraphs[0]; h.alignment=WD_ALIGN_PARAGRAPH.CENTER
r=h.add_run('AIESI 2027  |  UNETI  |  BẢN THẢO NGHIÊN CỨU'); r.font.name='Times New Roman'; r.font.size=Pt(9); r.font.color.rgb=RGBColor(100,110,120)
f=sec.footer.paragraphs[0]; f.alignment=WD_ALIGN_PARAGRAPH.CENTER
rr=f.add_run('Y_te_v2 • '); rr.font.name='Times New Roman'; rr.font.size=Pt(9)
fld=OxmlElement('w:fldSimple'); fld.set(qn('w:instr'),'PAGE'); f._p.append(fld)

def set_cell_shading(cell,fill):
    tcPr=cell._tc.get_or_add_tcPr(); shd=OxmlElement('w:shd'); shd.set(qn('w:fill'),fill); tcPr.append(shd)
def set_cell_text(cell,text,bold=False,color=None,size=8.5,align=WD_ALIGN_PARAGRAPH.LEFT):
    cell.text=''; p=cell.paragraphs[0]; p.alignment=align; p.paragraph_format.space_after=Pt(0); p.paragraph_format.space_before=Pt(0)
    p.paragraph_format.line_spacing=1.0
    r=p.add_run(str(text)); r.font.name='Times New Roman'; r._element.get_or_add_rPr().rFonts.set(qn('w:eastAsia'),'Times New Roman'); r.font.size=Pt(size); r.bold=bold
    if color: r.font.color.rgb=RGBColor(*color)
    cell.vertical_alignment=WD_CELL_VERTICAL_ALIGNMENT.CENTER

def add_table(headers,rows,widths=None,size=8.3):
    t=doc.add_table(rows=1,cols=len(headers)); t.alignment=WD_TABLE_ALIGNMENT.CENTER; t.style='Table Grid'; t.autofit=False
    for i,x in enumerate(headers):
        set_cell_text(t.rows[0].cells[i],x,True,(255,255,255),size,WD_ALIGN_PARAGRAPH.CENTER); set_cell_shading(t.rows[0].cells[i],'173B57')
    trPr=t.rows[0]._tr.get_or_add_trPr(); rep=OxmlElement('w:tblHeader'); rep.set(qn('w:val'),'true'); trPr.append(rep)
    for ri,row in enumerate(rows):
        cells=t.add_row().cells
        for i,x in enumerate(row):
            set_cell_text(cells[i],x,False,None,size,WD_ALIGN_PARAGRAPH.CENTER if i>0 else WD_ALIGN_PARAGRAPH.LEFT)
            if ri%2==1: set_cell_shading(cells[i],'F2F5F8')
    if widths:
        for row in t.rows:
            for i,w in enumerate(widths): row.cells[i].width=Cm(w)
    doc.add_paragraph().paragraph_format.space_after=Pt(1)
    return t

def p(text='',bold_lead=None,italic=False,align=None,size=None):
    x=doc.add_paragraph()
    if align is not None: x.alignment=align
    if bold_lead and text.startswith(bold_lead):
        r=x.add_run(bold_lead); r.bold=True; x.add_run(text[len(bold_lead):])
    else:
        r=x.add_run(text); r.italic=italic
    if size:
        for rr in x.runs: rr.font.size=Pt(size)
    return x

def heading(text,level=1): doc.add_heading(text,level=level)
def caption(text):
    x=doc.add_paragraph(); x.alignment=WD_ALIGN_PARAGRAPH.CENTER; x.paragraph_format.keep_with_next=True; x.paragraph_format.space_after=Pt(4)
    r=x.add_run(text); r.bold=True; r.font.name='Times New Roman'; r.font.size=Pt(10.5)
def figure(path,cap,width=15.5):
    x=doc.add_paragraph(); x.alignment=WD_ALIGN_PARAGRAPH.CENTER; x.paragraph_format.space_after=Pt(1)
    x.add_run().add_picture(str(path),width=Cm(width)); caption(cap)
def page(): doc.add_page_break()
def bullet(text):
    x=doc.add_paragraph(style='List Bullet'); x.paragraph_format.space_after=Pt(2); x.add_run(text)
def note(text):
    x=doc.add_paragraph(); x.paragraph_format.left_indent=Cm(.45); x.paragraph_format.right_indent=Cm(.3)
    x.paragraph_format.space_before=Pt(2); x.paragraph_format.space_after=Pt(6)
    r=x.add_run(text); r.italic=True; r.font.size=Pt(9.5); r.font.color.rgb=RGBColor(90,100,110)

# Title page
x=doc.add_paragraph(); x.alignment=WD_ALIGN_PARAGRAPH.CENTER; x.paragraph_format.space_before=Pt(18)
r=x.add_run('TỪ DỰ BÁO ĐẾN ĐỘ TIN CẬY: KIỂM TOÁN DỮ LIỆU, ĐỊNH NGHĨA NHÃN VÀ KIỂM CHỨNG MÔ HÌNH HỌC MÁY ĐA BỆNH LÝ'); r.bold=True; r.font.name='Times New Roman'; r.font.size=Pt(16)
x=doc.add_paragraph(); x.alignment=WD_ALIGN_PARAGRAPH.CENTER
r=x.add_run('Nghiên cứu thực nghiệm trên Cardio, Diabetes, Hypertension và NHANES CDC 2009–2012'); r.italic=True; r.font.size=Pt(12)
for text in ['[Họ và tên tác giả 1]¹, [Họ và tên tác giả 2]¹*','¹ [Khoa/Bộ môn], Trường Đại học Kinh tế – Kỹ thuật Công nghiệp, Việt Nam','*Tác giả liên hệ: [Email]']:
    x=doc.add_paragraph(); x.alignment=WD_ALIGN_PARAGRAPH.CENTER; x.paragraph_format.space_after=Pt(1); x.add_run(text)
doc.add_paragraph()
p('Bản thảo V5 – ngày 29/11/2026',align=WD_ALIGN_PARAGRAPH.CENTER,size=10)
p('Trạng thái: báo cáo thực nghiệm và kiểm toán phương pháp; chưa phải xác nhận lâm sàng hoặc đánh giá triển khai thực tế.',align=WD_ALIGN_PARAGRAPH.CENTER,size=10)

# Abstract
heading('Tóm tắt',1)
abstract=('Nghiên cứu đánh giá ảnh hưởng của chất lượng dữ liệu, định nghĩa nhãn và thiết kế kiểm chứng đến độ tin cậy của học máy y tế. Sáu bài toán được khảo sát trên Cardio, Diabetes, Hypertension Kaggle và NHANES CDC 2009–2012; mỗi bài toán được xử lý theo hai chính sách legacy_v2 và strict_v3. Trong môi trường Python 3.13.5 có lockfile, Repeated Nested CV ở cấu hình chẩn đoán nhanh sử dụng hai mô hình Logistic Regression và LightGBM, hai lần lặp, ba outer folds và hai inner folds; các baseline Majority, Age-only và Age+BMI được đánh giá trên cùng outer folds. Strict V3 đạt ROC-AUC từ 0,498 đến 0,976; Diabetes Full có AUC cao nhưng chứa các xét nghiệm gần tiêu chí định nghĩa nhãn, còn Hypertension Kaggle gần mức ngẫu nhiên. Một sensitivity analysis grouped theo exact feature profile được thực hiện trên cả inner và outer splits. NHANES CDC 2009–2012 được thay cho bản resample giáo dục cũ; trong 11.335 người trưởng thành có ít nhất hai cặp đo huyết áp hợp lệ, tỷ lệ tăng huyết áp đo tại một buổi khảo sát có trọng số MEC4YR là 34,11% (95% CI 32,33–35,89). Split Conformal được đánh giá trên phân hoạch train/calibration/locked-test độc lập; tỷ lệ abstain dao động từ 5,5% đến 74,2%. Fairness và robustness được tính trên cùng locked-test predictions. Kết quả hỗ trợ một kết luận trọng tâm: hiệu năng phân biệt cao không đủ để xác lập độ tin cậy; endpoint, nguồn dữ liệu, calibration, tính đại diện và khả năng từ chối dự báo phải được xem xét đồng thời. Các kết quả Nested CV hiện là quick diagnostics, chưa thay thế benchmark đầy đủ năm mô hình hoặc ngoại kiểm lâm sàng.')
p(abstract)
p('Từ khóa: Calibration; Conformal Prediction; Data Quality; Fairness; Healthcare Machine Learning; NHANES; Reproducibility.',bold_lead='Từ khóa:')

heading('1. Giới thiệu',1)
p('Các mô hình học máy trong y tế thường được trình bày bằng ROC-AUC hoặc Accuracy, nhưng các chỉ số phân biệt không tự chứng minh rằng nhãn mục tiêu hợp lệ, xác suất được hiệu chuẩn, hay mô hình có thể chuyển giao sang quần thể khác. TRIPOD+AI cung cấp hướng dẫn báo cáo minh bạch cho nghiên cứu mô hình dự báo; PROBAST+AI hỗ trợ đánh giá chất lượng, nguy cơ sai lệch và khả năng áp dụng. Hai khung này có vai trò bổ sung chứ không thay thế nhau [1,2].')
p('Y_te_v2 được tái định vị thành nghiên cứu thực nghiệm về độ tin cậy của bằng chứng AI y tế. Thay vì tối ưu điểm AUC, nghiên cứu tập trung vào: (i) tính toàn vẹn và nguồn gốc dữ liệu; (ii) sự tương thích giữa biến dự báo và định nghĩa nhãn; (iii) so sánh công bằng với baseline trên cùng folds; (iv) độ nhạy với profile lặp; (v) calibration, conformal, fairness và robustness; và (vi) dấu vết tái lập.')
heading('1.1. Câu hỏi nghiên cứu',2)
for s in [
 'RQ1: Chính sách làm sạch strict_v3 thay đổi số lượng mẫu và hiệu năng so với legacy_v2 như thế nào?',
 'RQ2: Mô hình học máy có tạo thêm giá trị so với Majority, Age-only và Age+BMI trên cùng outer folds không?',
 'RQ3: Hiệu năng có thay đổi khi các exact feature profile được giữ cùng nhóm ở cả inner và outer CV không?',
 'RQ4: Mức độ calibration, coverage và abstention của Split Conformal trên locked test là bao nhiêu?',
 'RQ5: Các chỉ số fairness và robustness thay đổi ra sao trên cùng strict locked-test predictions?',
 'RQ6: Tập NHANES CDC 2009–2012 có đủ nguồn gốc, thiết kế khảo sát và định nghĩa endpoint để thay thế bản NHANES resample giáo dục không?']:
    bullet(s)
heading('1.2. Đóng góp và phạm vi khẳng định',2)
p('Đóng góp chính là một quy trình audit-to-evidence (từ kiểm toán đến bằng chứng) có lưu source hash, environment lock, split indices, model outputs và claim–evidence ledger; một audit NHANES CDC với trọng số và thiết kế khảo sát; cùng các phân tích nested/grouped CV, Conformal, fairness và robustness. Nghiên cứu không tuyên bố chẩn đoán lâm sàng, dự báo nguy cơ tương lai, tính đại diện dân số từ holdout ngẫu nhiên, hoặc ngoại kiểm độc lập.')
figure(fig1,'Hình 1. Quy trình nghiên cứu V5: từ nguồn dữ liệu đến kiểm soát bằng chứng.',15.7)

heading('2. Dữ liệu và định nghĩa endpoint',1)
p('Sáu cấu hình được đưa vào ma trận chính: Cardio Full, Cardio Screening, Diabetes Full, Diabetes Screening, Hypertension Kaggle và NHANES CDC 2009–2012. Mỗi cấu hình có hai chính sách làm sạch legacy_v2 và strict_v3. “Full” và “Screening” là hai không gian đặc trưng cho hai bối cảnh sử dụng; không được diễn giải như hai cohort độc lập.')
dataset_rows=[]
for task,label,tag in TASKS:
    cfg=nested[task]['strict']['configuration']
    source={'cardio':'cardio_train_cleaned.csv','cardio_screening':'cardio_train_cleaned.csv','diabetes':'diabetes_prediction_dataset.csv','diabetes_screening':'diabetes_prediction_dataset.csv','hypertension':'hypertension_dataset.csv','hypertension_nhanes_cdc':'nhanes_cdc_2009_2012.csv'}[task]
    endpoint={'cardio':'Nhãn nguồn CVD của bộ dữ liệu công khai','cardio_screening':'Nhãn nguồn CVD; subset đặc trưng sàng lọc','diabetes':'Nhãn nguồn diabetes; có HbA1c/glucose ở Full','diabetes_screening':'Nhãn nguồn diabetes; bỏ xét nghiệm gần định nghĩa','hypertension':'Nhãn nguồn Kaggle; cần xác minh tính hợp lệ','hypertension_nhanes_cdc':'Tăng huyết áp đo tại một buổi khảo sát; SBP/DBP mean'}[task]
    dataset_rows.append([label,f'{cfg["n"]:,}'.replace(',','.'),pct(cfg['positive_rate'],1),source,endpoint])
caption('Bảng 1. Sáu cấu hình và quy mô phân tích ở strict_v3.')
add_table(['Cấu hình','N','Tỷ lệ dương','Nguồn','Endpoint / ghi chú'],dataset_rows,[3.0,1.3,1.6,3.7,6.2],7.8)
note('Cardio và Diabetes là các dataset công khai đã xử lý trong repository; NHANES CDC là tệp gộp người dùng cung cấp. Hash của file gộp đã lưu, nhưng chưa có XPT thành phần và script ghép CDC để xác nhận toàn bộ lineage độc lập.')

heading('2.1. Thay thế nguồn NHANES cũ',2)
p('Bản NHANES từ package R `NHANES` được chuyển sang archive và không còn là nguồn chính. Tệp mới `nhanes_cdc_2009_2012.csv` có 20.293 hàng, 112 cột và SEQN duy nhất. File bao gồm hai chu kỳ: 10.537 người năm 2009–2010 và 9.756 người năm 2011–2012. SHA-256 của tệp gộp được lưu trong `EXECUTION_MANIFEST_V5.json` để tránh sao chép nhầm hash giữa các phiên bản.')
p('Tệp có WTMEC2YR, WTMEC4YR, SDMVSTRA và SDMVPSU. Giá trị WTMEC4YR bằng đúng một nửa WTMEC2YR trong các dòng có weight dương, phù hợp công thức CDC khi gộp hai chu kỳ 2009–2010 và 2011–2012 [3]. CDC yêu cầu chọn đúng sample weight theo component; blood pressure đo trong MEC sử dụng MEC exam weight [3]. File có 29 strata, 62 masked PSU và design df = 33 trong domain phân tích.')
figure(fig2,'Hình 2. Luồng mẫu từ tệp NHANES gộp đến phân tích người trưởng thành và locked test.',15.0)
nh_rows=[
 ['Tệp gộp nguồn','20.293','SEQN duy nhất; 10.537 / 9.756 theo chu kỳ'],
 ['Người trưởng thành MEC có ≥2 cặp BP hợp lệ','11.335','4.204 endpoint dương; 11.335 dùng trong audit chính'],
 ['Locked test nội bộ','2.267','841 endpoint dương; không phải external validation'],
 ['Thiết kế khảo sát','29 strata / 62 PSU','MEC4YR; df=33'],
]
caption('Bảng 2. Kiểm toán nguồn và mẫu NHANES CDC 2009–2012.')
add_table(['Thành phần','Quy mô','Ghi chú'],nh_rows,[4.4,2.5,8.9],8.3)
heading('2.2. Xác định endpoint huyết áp',2)
p('Endpoint chính được đặt tên `survey_measured_elevated_bp_single_exam`: trung bình các cặp SBP/DBP hợp lệ đạt SBP ≥130 mmHg hoặc DBP ≥80 mmHg, với tối thiểu hai lần đo hợp lệ ở người trưởng thành MEC. Đây là huyết áp tăng theo phép đo tại một buổi khảo sát, không phải chẩn đoán tăng huyết áp đã xác nhận hoặc bệnh mới mắc.')
p('Có 44.126 cặp đo được kiểm tra; không phát hiện cặp đo vi phạm các quy tắc cấu trúc trong audit. 239 lần đo có DBP=0 được giữ lại vì codebook CDC BPX cho phép DBP bằng 0; SBP phải lớn hơn DBP, các phép đo huyết áp là số chẵn và SBP không vượt 300 mmHg [4]. Không tự động loại DBP=0 như một lỗi.')
p('Trong domain ≥2 readings, N=11.335, có 4.204 trường hợp dương. Prevalence không trọng số là 37,09%; prevalence có trọng số WTMEC4YR là 34,11% (Taylor linearization 95% CI 32,33–35,89; df=33). Sensitivity với ≥1 reading là 34,20%; ≥3 readings là 34,00%; ngưỡng SBP≥140 hoặc DBP≥90 cho 14,30%. Đây là tỷ lệ endpoint đo tại một thời điểm khảo sát, không phải tỷ lệ chẩn đoán tăng huyết áp.')
figure(fig3,'Hình 3. Phân tích độ nhạy của prevalence theo số lần đo hợp lệ và ngưỡng huyết áp.',15.0)
p('Các câu hỏi tự khai báo tăng huyết áp và điều trị (`BPQ020`, `BPQ030`, `BPQ040A`, `BPQ050A`) không có trong tệp mới. Vì vậy, chưa thể lập endpoint “được bác sĩ chẩn đoán” hoặc “đang dùng thuốc” chỉ từ file này. Cần ghép BPQ_F và BPQ_G theo SEQN, giữ lại codebook và lineage gốc trước khi triển khai endpoint thứ hai [5,6].')

heading('3. Phương pháp',1)
heading('3.1. Hai chính sách dữ liệu',2)
p('`legacy_v2` giữ lại chính sách làm sạch lịch sử để có điểm đối chiếu. `strict_v3` áp dụng các kiểm tra dữ liệu theo endpoint và source-specific rules. Với NHANES CDC, một chính sách riêng được sử dụng: chỉ lấy người trưởng thành MEC, xác thực từng cặp đọc theo BPX codebook, giữ DBP=0 hợp lệ, lấy mean của các cặp đọc hợp lệ và yêu cầu tối thiểu hai lần đo ở phân tích chính. Không áp dụng rule loại DBP=0 của source khác.')
p('Với Diabetes, HbA1c và glucose được coi là biến nguy cơ target proxy vì có quan hệ trực tiếp với tiêu chí xác định diabetes. ADA 2026 nêu các tiêu chí gồm A1C ≥6,5%, fasting plasma glucose ≥126 mg/dL, 2-hour OGTT ≥200 mg/dL hoặc random glucose ≥200 mg/dL kèm triệu chứng; khi không có tăng đường huyết rõ ràng cần xét nghiệm xác nhận [7]. Do không có hồ sơ xác minh quy tắc tạo nhãn nguồn và fasting status đầy đủ trong dataset Kaggle, AUC Diabetes Full không được diễn giải là dự báo phát hiện sớm.')
heading('3.2. Môi trường và khả năng tái lập',2)
p('Môi trường được đóng băng bằng pip freeze lockfile `requirements-lock-portable-py313.txt`, Python 3.13.5 trên Linux x86_64; giới hạn CPU thread của OMP, BLAS, MKL và NumExpr về 1. Docker và R không có trong runtime, nên không tạo container image và không chạy package survey của R. Commit release hiện tại: 9457ba91a26152671dd9394680f54d5c40e06d96. Tất cả raw input chính có SHA-256 trong `EXECUTION_MANIFEST_V5.json`. Nested CV lưu split indices, sample order map và prediction arrays; Split Conformal lưu train/calibration/test indices và locked predictions.')
note('Provenance caveat: phần lớn Nested CV và Conformal artifacts được sinh trước khi commit release cuối, trong working tree có thay đổi; các code changes sau đó được commit không đổi thành 9457ba9. Các JSON gốc vẫn giữ git_commit/dirty flag tại thời điểm chạy. Không sửa metadata lịch sử để làm cho chúng có vẻ đã chạy trên clean checkout.')
heading('3.3. Repeated Nested CV và baseline',2)
p('Nested CV quick profile: 2 lần lặp, 3 outer folds, 2 inner folds; Logistic Regression và LightGBM là hai thuật toán candidate. Trong mỗi outer fold, inner CV chọn thuật toán theo ROC-AUC trung bình. Các baseline Majority, Age-only Logistic Regression và Age+BMI Logistic Regression được đánh giá trên cùng outer test folds. Chỉ số gồm ROC-AUC, Average Precision (AP), Brier score, ECE, calibration slope và calibration-in-the-large (CIL). Khoảng tin cậy là Nadeau–Bengio corrected intervals trên sáu fold estimates; đây là xấp xỉ, không phải khoảng tin cậy dựa trên cohort độc lập [8].')
p('Cấu hình này là quick diagnostic profile, không phải cấu hình benchmark chính thức năm mô hình. Mặc dù repository có các thuật toán khác, các lần chạy trong ma trận V5 hiện báo cáo hai candidate để kiểm soát thời gian và tài nguyên. Không được kết luận đây là kết quả tối ưu trên toàn bộ họ mô hình.')
heading('3.4. Grouped nested CV',2)
p('Sensitivity analysis grouped giữ exact feature profiles cùng fold trong cả inner và outer splits. Các hàng có profile giống hệt được gom thành một group; singleton profiles được stratify để cân bằng folds. Đây không phải participant-level split, vì ID bệnh nhân đáng tin cậy không tồn tại trong hầu hết dataset. Với NHANES CDC, SEQN duy nhất nên participant-level grouping không làm thay đổi phân hoạch; đây là ràng buộc không tách người tham gia, nhưng không tạo thêm thông tin về repeated records.')
heading('3.5. Split Conformal, fairness và robustness',2)
p('Split Conformal sử dụng train/calibration/locked-test theo tỷ lệ 60/20/20 và alpha=0,10. Mô hình được chọn bằng inner 3-fold CV chỉ trên train; ngưỡng conformal được tính từ calibration, không dùng test. Bộ candidate gồm Logistic Regression và LightGBM. Báo cáo coverage tổng, class-conditional coverage, average set size, singleton, ambiguous set (hai nhãn) và empty set (không có nhãn). Abstain được coi là ambiguous hoặc empty; empty không được đổi thành nhãn âm.')
p('Fairness và calibration được tính từ cùng locked-test predictions. Các nhóm được báo cáo với n, số biến cố, prevalence, TPR, FPR, PPV, Brier, ROC-AUC và khoảng Wilson/bootstrap. Robustness perturbations là stress tests mô phỏng (MCAR feature missingness và Gaussian noise scale theo SD train). Cycle heterogeneity trên NHANES là khác biệt quan sát giữa hai chu kỳ trong cùng nguồn, không phải ngoại kiểm độc lập.')
heading('3.6. Đa kiểm định',2)
p('Holm step-down được tính lại trên hai họ so sánh đã định trước: (i) 12 kiểm định LightGBM so với Logistic Regression (sáu task × hai chính sách); (ii) 36 kiểm định nested-selected model so với ba baseline (12 cấu hình × ba baseline) [9]. Nadeau–Bengio p-values là xấp xỉ; do quick profile có sáu outer fold estimates, các kết quả chỉ là exploratory. Không diễn giải các p-value này như xác nhận confirmatory.')

heading('4. Kết quả thực nghiệm',1)
heading('4.1. Repeated Nested CV strict_v3',2)
rows=[]
for task,label,tag in TASKS:
    m=nested[task]['strict']['nested_selected_model_metrics']
    rows.append([label,
      fmt(m['roc_auc']['mean_over_repeats_pooled'],4)+f' [{fmt(m["roc_auc"]["corrected_ci_lower"],4)}–{fmt(m["roc_auc"]["corrected_ci_upper"],4)}]',
      fmt(m['average_precision']['mean_over_repeats_pooled'],4)+f' [{fmt(m["average_precision"]["corrected_ci_lower"],4)}–{fmt(m["average_precision"]["corrected_ci_upper"],4)}]',
      fmt(m['brier']['mean_over_repeats_pooled'],4)+f' [{fmt(m["brier"]["corrected_ci_lower"],4)}–{fmt(m["brier"]["corrected_ci_upper"],4)}]',
      fmt(m['calibration_slope']['mean_over_repeats_pooled'],3)+f' [{fmt(m["calibration_slope"]["corrected_ci_lower"],3)}–{fmt(m["calibration_slope"]["corrected_ci_upper"],3)}]',
      fmt(m['calibration_in_the_large']['mean_over_repeats_pooled'],3)+f' [{fmt(m["calibration_in_the_large"]["corrected_ci_lower"],3)}–{fmt(m["calibration_in_the_large"]["corrected_ci_upper"],3)}]'])
caption('Bảng 3. Strict V3: hiệu năng nested-selected model (quick diagnostic profile; NB CI xấp xỉ).')
add_table(['Task','ROC-AUC (NB CI)','AP (NB CI)','Brier (NB CI)','Slope (NB CI)','CIL (NB CI)'],rows,[2.7,2.7,2.35,2.35,2.35,2.05],6.8)
figure(fig4,'Hình 4. ROC-AUC Strict V3 và khoảng tin cậy Nadeau–Bengio (xấp xỉ).',15.2)
p('Diabetes Full đạt ROC-AUC 0,9761 nhưng calibration slope khoảng 0,747 và CIL khoảng −1,94; đây là cảnh báo dự báo xác suất quá cực đoan/overprediction theo calibration fit, dù khả năng phân biệt cao. Diabetes Screening đạt AUC 0,8302, AP 0,3125, Brier 0,1760, slope 0,943 và CIL −2,353; khả năng xếp hạng khiêm tốn và calibration mức intercept còn lệch mạnh. Cardio Full đạt AUC 0,7981; Cardio Screening 0,7827. NHANES CDC đạt AUC 0,7375 trên endpoint đo huyết áp một buổi. Hypertension Kaggle AUC 0,4993 và AP xấp xỉ prevalence; mô hình không tạo khả năng phân biệt đáng kể.')
heading('4.2. So sánh baseline trên cùng outer folds',2)
rows=[]
for task,label,tag in TASKS:
    pm=nested[task]['strict']['per_model_fold_metrics']
    rows.append([label,fmt(pm['AgeOnly_LR']['roc_auc']['fold_level_mean'],3),fmt(pm['AgeBMI_LR']['roc_auc']['fold_level_mean'],3),fmt(pm['LogisticRegression']['roc_auc']['fold_level_mean'],3),fmt(pm['LightGBM']['roc_auc']['fold_level_mean'],3)])
caption('Bảng 4. ROC-AUC của baseline và thuật toán trên cùng outer folds.')
add_table(['Task','Age-only','Age+BMI','Logistic','LightGBM'],rows,[4.5,2.2,2.2,2.4,2.4],8.2)
figure(fig5,'Hình 5. So sánh các baseline và mô hình ML trên cùng outer-fold partitions.',15.5)
p('Kết quả cho thấy giá trị tăng thêm của mô hình ML không đồng nhất. Diabetes Screening chỉ cao hơn Age+BMI khoảng 0,018 AUC ở quick profile, trong khi Diabetes Full cao hơn nhưng bị giới hạn diễn giải vì feature/label proximity. NHANES CDC LightGBM không vượt baseline Age+BMI (AUC khoảng 0,719 so với 0,720), trong khi Logistic Regression là mô hình được chọn trên outer folds, AUC khoảng 0,737. Hypertension Kaggle không vượt baseline có ý nghĩa thực tiễn.')
heading('4.3. Đối chiếu legacy_v2 và strict_v3',2)
rows=[]
for task,label,tag in TASKS:
    leg=nested[task]['legacy']; st=nested[task]['strict']
    n0=leg['configuration']['n']; n1=st['configuration']['n']
    a0=leg['nested_selected_model_metrics']['roc_auc']['mean_over_repeats_pooled']; a1=st['nested_selected_model_metrics']['roc_auc']['mean_over_repeats_pooled']
    rows.append([label,f'{n0:,}'.replace(',','.'),f'{n1:,}'.replace(',','.'),fmt(a0,4),fmt(a1,4),fmt(a1-a0,5)])
caption('Bảng 5. So sánh legacy_v2 và strict_v3 theo sample count và ROC-AUC quick profile.')
add_table(['Task','N legacy','N strict','AUC legacy','AUC strict','Δ AUC'],rows,[3.4,2.1,2.1,2.2,2.2,1.8],7.9)
p('Trong ma trận quick profile, AUC giữa legacy và strict gần như không thay đổi ở năm task, và NHANES CDC chỉ khác rất nhỏ. Kết quả này không chứng minh hai chính sách tương đương về mọi mặt; thay đổi tuổi, số lượng mẫu và quy tắc đọc BP phải được xem xét bằng data audit. Nhất là NHANES, N strict giảm từ 11.428 (≥1 reading) xuống 11.335 (≥2 readings), trong khi endpoint sensitivity cho thấy prevalence có trọng số gần nhau ở các yêu cầu ≥1, ≥2 và ≥3 lần đo.')
heading('4.4. Sensitivity grouped exact feature profile',2)
rows=[]
for task,label,tag in TASKS:
    a=nested[task]['strict']['nested_selected_model_metrics']['roc_auc']['mean_over_repeats_pooled']
    b=nested[task]['group']['nested_selected_model_metrics']['roc_auc']['mean_over_repeats_pooled']
    rows.append([label,fmt(a,4),fmt(b,4),fmt(b-a,4),'1 repeat'])
caption('Bảng 6. Grouped exact-profile Nested CV strict_v3: so sánh mô tả.')
add_table(['Task','Stratified CV','Grouped CV','Δ grouped','Ghi chú'],rows,[4.2,2.4,2.4,2.0,2.4],8)
figure(fig6,'Hình 6. Độ nhạy khi giữ exact feature profile trong cùng fold.',15.2)
p('Grouped CV ở đây chỉ có một repeat, trong khi stratified CV có hai repeats; vì vậy chênh lệch AUC chỉ mang tính mô tả, không phải paired inference. AUC gần như ổn định ở các dataset, nhưng đây không loại trừ rò rỉ theo người bệnh/địa điểm/thời gian. Exact profile group là một sensitivity check, không thay thế participant-level split.')
heading('4.5. Split Conformal trên strict locked test',2)
rows=[]
for task,label,tag in TASKS:
    c=nested[task]['conformal']; t=c['independent_test']
    ci=t['coverage_clopper_pearson_95']
    abst=t['frac_uncertain']+t['frac_empty']
    rows.append([label,f'{c["n_train"]:,}/{c["n_calibration"]:,}/{c["n_test"]:,}'.replace(',','.'),fmt(t['coverage']*100,2)+f' [{fmt(ci[0]*100,2)}–{fmt(ci[1]*100,2)}]',fmt(t['mean_set_size'],3),pct(t['frac_singleton']),pct(t['frac_uncertain']),pct(t['frac_empty'])])
caption('Bảng 7. Split Conformal: train/calibration/locked-test, coverage và kích thước tập.')
add_table(['Task','N train/cal/test','Coverage % (95% CP CI)','Mean set','Singleton','Ambiguous','Empty'],rows,[3.0,2.8,3.3,1.5,1.5,1.5,1.2],6.7)
class_rows=[]
for task,label,tag in TASKS:
    t=nested[task]['conformal']['independent_test']
    class_rows.append([label,
       f'{t["n_class_negative"]:,}'.replace(',','.'),pct(t['coverage_class_negative']),
       f'{t["n_class_positive"]:,}'.replace(',','.'),pct(t['coverage_class_positive'])])
caption('Bảng 8. Coverage có điều kiện theo lớp trên locked test (không phải đảm bảo class-conditional của thuật toán).')
add_table(['Task','n lớp 0','Coverage lớp 0','n lớp 1','Coverage lớp 1'],class_rows,[4.0,2.4,3.1,2.4,3.1],7.8)
figure(fig7,'Hình 7. Coverage và abstention trên locked test strict_v3.',15.2)
p('Coverage test dao động khoảng 89,4–90,7%. Khoảng Clopper–Pearson là nhị thức không trọng số trên test split; với NHANES đây không phải khoảng tin cậy thiết kế khảo sát. Diabetes Full có empty set 5,54%; empty set không được coi là âm tính. Hypertension Kaggle có ambiguous set 74,17%, và NHANES CDC 54,52%; điều này cho thấy abstention có thể lớn khi mô hình không đủ tự tin. Bảng 8 trình bày coverage thực nghiệm theo lớp; Split Conformal chuẩn chỉ bảo đảm marginal coverage dưới giả định exchangeability, không mặc định bảo đảm coverage riêng cho từng lớp. Quy tắc abstain đề xuất: tập {0} hoặc {1} cho phép xuất lớp tương ứng; tập {0,1} phải trả trạng thái “không kết luận/ cần đánh giá bổ sung”; tập rỗng phải trả “không hợp lệ/không kết luận” và chuyển kiểm tra chất lượng dữ liệu, tuyệt đối không đổi thành âm tính. Đây là chính sách báo cáo được đề xuất, chưa khẳng định đã triển khai vào quy trình chăm sóc lâm sàng.')
heading('4.6. Calibration, fairness và robustness',2)
figure(fig8,'Hình 8. Calibration plots của sáu strict locked-test prediction sets (10 quantile bins).',15.5)
p('Calibration trên locked test cho thấy không phải dataset nào có xác suất đáng tin như nhau. Diabetes Full có AUC cao nhưng Brier 0,0464, ECE 0,0627, slope 0,745 và CIL −1,874; Diabetes Screening có ECE 0,2732 và CIL −2,339; cần recalibration nhưng chỉ sau khi khóa mô hình và dùng tập hiệu chuẩn độc lập. Hypertension Kaggle có slope gần 0 và AUC gần 0,5, vì vậy không nên hiệu chuẩn nhằm tạo cảm giác mô hình có giá trị dự báo.')
figure(fig9,'Hình 9. Độ chênh TPR lớn nhất giữa các nhóm trong từng định nghĩa subgroup; mô tả, không phải kết luận fairness toàn diện.',15.0)
p('Bảng subgroup tổng hợp được cung cấp kèm báo cáo tại `submission/SUPPLEMENTARY_FAIRNESS_SUBGROUPS_V5.csv`; mỗi dòng lưu n, event_n, non_event_n, prevalence, TPR, FPR, PPV, Brier, ROC-AUC, ECE, calibration slope/intercept/CIL và CI. Với nhóm có n hoặc số biến cố quá nhỏ, một số chỉ số được để trống thay vì ước lượng không ổn định. Khoảng TPR theo giới/tuổi thay đổi theo dataset; khi nhóm nhỏ, CI rộng và không nên dùng một ngưỡng 0,10 như chuẩn tuyệt đối. Các CI NHANES trong bảng này là participant-bootstrap/Wilson nội bộ, không phải CI có hiệu chỉnh thiết kế khảo sát. Hiệu chỉnh threshold có thể làm giảm một loại disparity nhưng đồng thời làm thay đổi sensitivity/specificity/PPV ở nhóm khác. Chưa đủ cơ sở để tuyên bố fairness đã được bảo đảm.')
figure(fig10,'Hình 10. Suy giảm ROC-AUC dưới perturbation mô phỏng MCAR và Gaussian noise; không phải dữ liệu distribution shift thực.',15.0)
p('Robustness được chia thành hai nguồn: (i) synthetic stress tests với missingness MCAR và Gaussian noise nhân với SD của tập train; (ii) quan sát khác biệt theo chu kỳ NHANES 2009–2010 và 2011–2012. Hai loại kết quả không được trộn. Cycle differences là internal temporal/period heterogeneity trong cùng survey source, không phải external validation.')

heading('5. Kết quả NHANES CDC và khả năng thay thế nguồn cũ',1)
p('Tệp mới là nguồn phù hợp hơn để làm phân tích mô tả và mô hình hóa endpoint huyết áp đo tại một buổi khảo sát so với bản resample giáo dục cũ. Nó có SEQN duy nhất, cycle code nhất quán, sample weights và masked strata/PSU. Nhưng dữ liệu mới hiện vẫn là merged extract do người dùng cung cấp; không có từng XPT component gốc và merge script để xác minh toàn bộ provenance. Do đó, kết luận về lineage là “được đối chiếu cấu trúc và mã biến”, không phải “đã tái tạo độc lập từ CDC XPT”.')
p('Endpoint huyết áp được tính từ hai chu kỳ bằng WTMEC4YR. Weighted prevalence ở domain người trưởng thành có ít nhất hai cặp đo hợp lệ là 34,11% (95% CI 32,33–35,89), tính bằng Taylor linearization với 29 strata/62 PSU và df=33. Không áp dụng trọng số survey vào các chỉ số AUC/Brier của random locked test hiện tại. Vì vậy các mô hình NHANES chỉ là internal holdout evaluation không trọng số; không được dùng để kết luận performance đại diện cho toàn dân số Hoa Kỳ.')
p('Để mở rộng nhãn, cần ghép BPQ_F và BPQ_G theo SEQN để có biến tự khai báo bác sĩ chẩn đoán và điều trị. Tài liệu CDC nêu cần chọn weight theo component ít phổ biến nhất, và với các biến đo tại MEC dùng MEC exam weight [3,5,6]. Nếu ghép biến xét nghiệm subsample, phải chuyển sang đúng subsample weights thay vì mặc định WTMEC4YR.')

heading('6. Hiệu chỉnh đa kiểm định và diễn giải thống kê',1)
holm_rows=[]
for famname,fam in [('LightGBM vs LogisticRegression',holm['family_1']),('Nested-selected vs baselines',holm['family_2'])]:
    rows_f=fam['rows']; sig=sum(bool(r['significant_holm_0_05']) for r in rows_f)
    holm_rows.append([famname,str(fam['n_tests']),str(sig),str(fam['n_tests']-sig),'Exploratory; NB approximate'])
caption('Bảng 9. Hiệu chỉnh Holm trên toàn bộ hai họ so sánh đã định trước.')
add_table(['Họ so sánh','Số kiểm định','p Holm <0,05','Không đạt','Giới hạn'],holm_rows,[4.5,2.2,2.2,2.0,3.7],8)
p('Holm điều chỉnh 12 kiểm định LightGBM vs LogisticRegression và 36 kiểm định nested-selected vs baseline. Một số khác biệt đạt ngưỡng sau hiệu chỉnh trong quick profile, nhưng các p-value dựa trên sáu outer-fold estimates và xấp xỉ Nadeau–Bengio; ước lượng phương sai từ số folds ít vẫn không đủ để xác nhận kết luận. Kết quả phải được kiểm tra lại ở benchmark 5 outer × 3 inner × 5 repeats, sau đó xác nhận bằng cohort độc lập nếu muốn kết luận về khả năng tổng quát hóa. Holm kiểm soát family-wise error rate cho family được định nghĩa trước; nó không sửa được bias do chọn outcome/family sau khi xem kết quả.')

heading('7. Thảo luận',1)
p('Kết quả cho thấy mức AUC cao không thể được tách khỏi định nghĩa endpoint và tính độc lập giữa predictors với outcome. Diabetes Full có AUC gần 0,98, nhưng HbA1c/glucose gần với tiêu chí chẩn đoán diabetes; ADA 2026 còn yêu cầu xét nghiệm xác nhận trong trường hợp không tăng đường huyết rõ [7]. Vì vậy, Full và Screening trả lời hai câu hỏi khác nhau: nhận diện trạng thái gần thời điểm đo so với sàng lọc bằng biến không xâm lấn. Chúng không được xếp thành một cuộc đua algorithm.')
p('Hypertension Kaggle có AUC gần ngẫu nhiên, Average Precision gần prevalence và calibration slope xấp xỉ 0; đây là ví dụ điển hình cho thấy chất lượng nhãn/định nghĩa target có thể giới hạn trần hiệu năng. Không nên “cứu” bộ dữ liệu bằng threshold tuning hoặc đổi thuật toán để tạo AUC đẹp. Bài học có giá trị nghiên cứu là cần kiểm toán nhãn trước huấn luyện.')
p('NHANES CDC mới cho phép mô tả prevalence có trọng số và giữ cấu trúc survey. Tuy nhiên, endpoint một lần khám không thay thế chẩn đoán lâm sàng; performance random holdout không phải population-level validation. Để tăng bằng chứng, cần thêm participant-level time split hoặc cohort độc lập được xây dựng cùng endpoint, và giữ trọng số/thiết kế phù hợp.')
p('Grouped profile CV không làm AUC biến động lớn trong lần phân tích hiện tại; nhưng do group split chỉ có một repeat và ID bệnh nhân thiếu ở các nguồn khác, kết quả không loại trừ leakage theo patient/site/time. Nadeau–Bengio interval được ghi đúng là xấp xỉ; bootstrap CI trên locked test là precision interval nội bộ và không khắc phục dataset shift.')

heading('8. Hạn chế và kế hoạch giảm thiểu',1)
lim_rows=[
 ['Quick Nested CV chỉ 2 models, 2 repeats, 3×2 folds','Benchmark đầy đủ 5 models; 5 outer × 3 inner × 5 repeats; lưu toàn bộ split/prediction','Chưa hoàn thành; hiện tại exploratory'],
 ['Mã nguồn của phần lớn run được sinh trước release commit, dirty flag true','Clean checkout re-run; checksum code/data; giữ runtime log gốc','Commit 9457ba9 tương ứng code changes; runtime JSON còn dirty flag'],
 ['Exact-profile group ≠ patient group','Có patient ID đáng tin thì participant-level split; nhóm theo hospital/time nếu thích hợp','NHANES SEQN duy nhất; dataset khác không có ID tin cậy'],
 ['NHANES merged extract chưa có XPT & merge script','Tải XPT gốc từng component, hash từng nguồn, lưu script ghép và codebook','Chưa hoàn tất lineage độc lập'],
 ['NHANES BPQ diagnosis/treatment variables thiếu','Ghép BPQ_F/BPQ_G bằng SEQN; xác lập endpoint survey diagnosis/medication','Chưa có BPQ trong file hiện tại'],
 ['Calibration/Conformal chưa phải clinical utility','External validation, recalibration protocol, decision curve với threshold được định trước','Chưa có external cohort'],
 ['Fairness CIs NHANES chưa survey-design-based','Dùng survey-weighted subgroup estimation với design variance; tránh kết luận từ bootstrap iid','Hiện tại subgroup CIs là Wilson/participant bootstrap'],
 ['Robustness hiện mô phỏng MCAR/Gaussian','Thêm missingness not at random, sensor/site shift và dataset shift thực','Không gộp mô phỏng với shift thực'],
 ['Không có prospective/clinical workflow evaluation','Nghiên cứu theo workflow với bác sĩ; đánh giá usability, harms, net benefit','Chưa thực hiện']
]
caption('Bảng 10. Ma trận giới hạn, biện pháp và trạng thái bằng chứng.')
add_table(['Giới hạn','Biện pháp cần làm','Trạng thái hiện tại'],lim_rows,[3.7,6.2,4.8],7.3)
heading('8.1. Thứ tự ưu tiên V6',2)
for s in [
 'P0 – Đóng băng clean checkout: chạy lại 12 cấu hình legacy/strict trên cùng commit sạch, lockfile và dữ liệu có SHA-256; kiểm tra split indices và sample order.',
 'P0 – Hoàn thiện benchmark: 5 outer × 3 inner × 5 repeats; mô hình và baseline dùng chung outer folds; chọn hyperparameters chỉ trong inner folds.',
 'P0 – NHANES provenance: thu hồi BPX_F/G, DEMO_F/G và BPQ_F/G XPT gốc; lưu hash, codebook version, merge log; so khớp từng SEQN và weights.',
 'P1 – Grouped/participant-level CV: exact profile và participant/site/time group nếu ID đủ tin cậy; tất cả grouping áp dụng cả inner và outer.',
 'P1 – Locked evaluation: giữ calibration/test độc lập, tái tạo Conformal, fairness, calibration và robustness từ một strict model version duy nhất.',
 'P1 – Survey-aware NHANES evaluation: dùng weights, strata, PSU cho prevalence và subgroup inference; không gọi random split là ngoại kiểm dân số.',
 'P2 – External validation: tìm cohort độc lập với endpoint tương thích, thiết kế cỡ mẫu theo precision target cho AUC, calibration và subgroup estimates; sau đó mới cân nhắc DCA/clinical utility.'
]: bullet(s)

heading('9. Kết luận',1)
p('Phiên bản V5 đã thay bản NHANES resample giáo dục cũ bằng tệp NHANES CDC 2009–2012 có SEQN, weight, strata và PSU; xây dựng endpoint huyết áp đo tại một buổi khảo sát có trọng số; hoàn thành ma trận quick Repeated Nested CV cho sáu bài toán theo legacy_v2 và strict_v3; chạy exact-feature-profile grouped sensitivity; tái đánh giá Split Conformal trên calibration và locked test độc lập; và tính fairness/robustness trên cùng strict prediction sets. Những kết quả này làm rõ rằng chất lượng nhãn và sự gần nhau giữa predictor/label có thể quan trọng hơn lựa chọn thuật toán.')
p('Tuy nhiên, các ước lượng Nested CV hiện là quick diagnostics với hai model candidate và sáu fold estimates; full research profile năm mô hình chưa hoàn tất. NHANES source mới vẫn cần XPT lineage và questionnaire BPQ để xác định diagnosis/treatment endpoint; model performance chưa có survey-weighted population evaluation hay external cohort. Do vậy, kết luận phù hợp là một framework kiểm toán và đánh giá nội bộ có truy nguyên, chưa phải AI chẩn đoán hoặc công cụ sàng lọc đã được xác nhận lâm sàng.')

heading('Tuyên bố và dữ liệu',1)
p('Xung đột lợi ích: [Các tác giả khai báo].')
p('Tài trợ: [Điền nguồn tài trợ hoặc ghi không có].')
p('Chia sẻ dữ liệu: dữ liệu nguồn công khai/được cung cấp được mô tả trong manifest; không chia sẻ thông tin định danh cá nhân ngoài mã SEQN khảo sát đã có trong dữ liệu công khai. Mã nguồn và manifest nằm trong gói dự án V5.')
p('Đạo đức: Phân tích thứ cấp trên dữ liệu khảo sát công khai/nguồn dữ liệu công khai. Nhóm tác giả cần rà soát yêu cầu của đơn vị và hội thảo trước khi nộp.')

heading('Tài liệu tham khảo',1)
refs=[
 '[1] Collins GS, Moons KGM, Dhiman P, et al. TRIPOD+AI statement: updated guidance for reporting clinical prediction models that use regression or machine learning methods. BMJ. 2024;385:e078378. doi:10.1136/bmj-2023-078378.',
 '[2] Moons KGM, Damen JA, Kaul T, et al. PROBAST+AI: an updated quality, risk of bias, and applicability assessment tool for prediction models using regression or artificial intelligence methods. BMJ. 2025;388:e082505. doi:10.1136/bmj-2024-082505.',
 '[3] National Center for Health Statistics. NHANES Tutorials: Weighting Module. Centers for Disease Control and Prevention. https://wwwn.cdc.gov/nchs/nhanes/tutorials/Weighting.aspx. Accessed 29 Nov 2026.',
 '[4] National Center for Health Statistics. NHANES 2011–2012: Blood Pressure Data (BPX_G), Documentation, Codebook, and Frequencies. CDC. https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2011/DataFiles/BPX_G.htm. Accessed 29 Nov 2026.',
 '[5] National Center for Health Statistics. NHANES 2009–2010: Blood Pressure Questionnaire (BPQ_F), Documentation, Codebook, and Frequencies. CDC. https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2009/DataFiles/BPQ_F.htm. Accessed 29 Nov 2026.',
 '[6] National Center for Health Statistics. NHANES 2011–2012: Blood Pressure Questionnaire (BPQ_G), Documentation, Codebook, and Frequencies. CDC. https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2011/DataFiles/BPQ_G.htm. Accessed 29 Nov 2026.',
 '[7] American Diabetes Association Professional Practice Committee. 2. Diagnosis and Classification of Diabetes: Standards of Care in Diabetes—2026. Diabetes Care. 2026;49(Suppl 1):S27–S49. doi:10.2337/dc26-S002.',
 '[8] Nadeau C, Bengio Y. Inference for the generalization error. Machine Learning. 2003;52:239–281. doi:10.1023/A:1024068626366.',
 '[9] Holm S. A simple sequentially rejective multiple test procedure. Scandinavian Journal of Statistics. 1979;6(2):65–70.',
 '[10] Vovk V, Gammerman A, Shafer G. Algorithmic Learning in a Random World. Springer; 2005.',
 '[11] Van Calster B, McLernon DJ, van Smeden M, Wynants L, Steyerberg EW. Calibration: the Achilles heel of predictive analytics. BMC Medicine. 2019;17:230. doi:10.1186/s12916-019-1466-7.'
]
for s in refs:
    x=doc.add_paragraph(); x.paragraph_format.left_indent=Cm(.5); x.paragraph_format.first_line_indent=Cm(-.5); x.paragraph_format.space_after=Pt(3)
    # Italicize journal and book titles in line with the AIESI template.
    italic_terms = [
        'BMJ', 'Diabetes Care', 'Machine Learning', 'Scandinavian Journal of Statistics',
        'Algorithmic Learning in a Random World', 'BMC Medicine'
    ]
    cursor = 0
    while cursor < len(s):
        matches = [(s.find(term, cursor), term) for term in italic_terms if s.find(term, cursor) >= 0]
        if not matches:
            rr=x.add_run(s[cursor:]); rr.font.size=Pt(9.5); break
        pos, term = min(matches, key=lambda z: z[0])
        if pos > cursor:
            rr=x.add_run(s[cursor:pos]); rr.font.size=Pt(9.5)
        rr=x.add_run(term); rr.font.size=Pt(9.5); rr.italic=True
        cursor = pos + len(term)

# Keep the appendix attached to the references where space permits; avoids an orphan page.
heading('Phụ lục A. Cấu hình thực nghiệm và file tái lập',1)
add_table(['Thành phần','Cấu hình đã thực hiện','Tình trạng'],[
 ['Environment','Python 3.13.5; pip freeze lock; Linux x86_64; thread caps=1','Đóng băng bằng lockfile; không có Docker image'],
 ['Git release','9457ba91a26152671dd9394680f54d5c40e06d96','Commit release; JSON lịch sử còn lưu commit/dirty flag lúc chạy'],
 ['Nested CV','6 task × 2 policy; 2 repeats; 3 outer × 2 inner; LR + LightGBM','12/12 summaries COMPLETE; quick profile'],
 ['Baselines','Majority, Age-only LR, Age+BMI LR trên cùng outer folds','Đã lưu per-model fold metrics'],
 ['Grouped CV','6 exact-profile grouped strict; NHANES participant-SEQN grouped','7/7 sensitivity summaries'],
 ['Conformal','6 strict split conformal; seed 20260101; 60/20/20','6/6 locked prediction sets'],
 ['Fairness/robustness','6 strict locked-test predictions; subgroup + simulated stress','6/6 outputs'],
 ['Multiplicity','Holm families: 12 model-vs-LR; 36 selected-vs-baselines','CSV + JSON đã lưu'],
 ['NHANES endpoint','MEC4YR, SDMVSTRA, SDMVPSU; primary ≥2 valid BP pairs','Audit JSON + endpoint sensitivity table'],
 ['Tests','96 targeted tests pass; full pytest timed out','Không tuyên bố full suite pass']
],[3.4,7.1,4.5],7.6)
p('Các artifact tái lập chính được liệt kê trong bảng dưới đây. Mở trực tiếp từ gói ZIP V5; mọi tệp kết quả đều giữ nguyên hash và split index.',size=9)
add_table(['Artifact','Đường dẫn trong dự án'],[
 ['Execution manifest','reports/revision_v5_execution/EXECUTION_MANIFEST_V5.json'],
 ['Holm correction','reports/revision_v5_execution/MULTIPLICITY_HOLM_V5.json'],
 ['NHANES source audit','reports/revision_v5_execution/NHANES_CDC_SOURCE_AUDIT_V1.json'],
 ['Environment lock','requirements-lock-portable-py313.txt'],
 ['Nested CV runs','reports/experiments/repeated_nested_cv/'],
 ['Conformal + locked test','reports/revision_v5_execution/conformal/'],
 ['Subgroup fairness detail','submission/SUPPLEMENTARY_FAIRNESS_SUBGROUPS_V5.csv']
],[4.2,10.5],7.8)

# Save
props=doc.core_properties; props.title='Y_te_v2 AIESI 2027 – Báo cáo thực nghiệm V5'; props.subject='Research audit and trustworthy healthcare ML'; props.author='Y_te_v2 Research Team'; props.keywords='NHANES, machine learning, calibration, conformal prediction, fairness, data quality'
doc.save(DOCX)
print('DOCX',DOCX)
print('FIGURES',FIG)
