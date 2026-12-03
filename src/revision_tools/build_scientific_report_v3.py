from pathlib import Path
import json, math, os, shutil, textwrap
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from docx import Document
from docx.shared import Cm, Pt, Inches, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.section import WD_SECTION
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.enum.style import WD_STYLE_TYPE

BASE = Path(r'/mnt/data/Y_te_v2_REVISION_V3_WORK')
OUT = Path(r'/mnt/data/Y_te_v2_REVISION_V3_WORK/submission/Y_te_v2_AIESI_2027_Bao_cao_viet_lai_V3.docx')
FIGDIR = Path(r'/mnt/data/Y_te_v2_REVISION_V3_WORK/reports/revision_v4/figures')
FIGDIR.mkdir(parents=True, exist_ok=True)

# ---------- Load source-of-truth artifacts ----------
results = (BASE/'reports/results/results_tables.md').read_text(encoding='utf-8')
quality = json.loads((BASE/'reports/data_quality_report.json').read_text(encoding='utf-8'))
integrity_audit = json.loads((BASE/'reports/revision_v4/data_integrity_audit.json').read_text(encoding='utf-8'))
group_cv = json.loads((BASE/'reports/experiments/group_cv/summary.json').read_text(encoding='utf-8'))
leakage = json.loads((BASE/'reports/experiments/leakage_audit/summary.json').read_text(encoding='utf-8'))
cardio_rob = json.loads((BASE/'reports/experiments/robustness_extended/cardio_robustness_extended.json').read_text(encoding='utf-8'))
cardio_fair = json.loads((BASE/'reports/experiments/fairness_extended/cardio_fairness_extended.json').read_text(encoding='utf-8'))
conf_files = {
    'Cardio – đầy đủ': 'cardio_split_conformal.json',
    'Cardio – sàng lọc': 'cardio_screening_split_conformal.json',
    'Diabetes – đầy đủ': 'diabetes_split_conformal.json',
    'Diabetes – sàng lọc': 'diabetes_screening_split_conformal.json',
    'Tăng huyết áp – NHANES-derived': 'hypertension_nhanes_split_conformal.json',
    'Tăng huyết áp – Kaggle': 'hypertension_split_conformal.json',
}
conformal = {k: json.loads((BASE/'reports/experiments/split_conformal'/v).read_text(encoding='utf-8')) for k,v in conf_files.items()}

def pct(x): return 100*float(x)

# ---------- Figure styling ----------
plt.rcParams.update({
    'font.family': 'Tinos', 'font.size': 10, 'axes.titlesize': 12,
    'axes.labelsize': 10, 'xtick.labelsize': 9, 'ytick.labelsize': 9,
    'legend.fontsize': 9, 'figure.facecolor': 'white', 'axes.facecolor': 'white',
    'axes.edgecolor': '#667085', 'axes.labelcolor': '#233044',
    'text.color': '#182230', 'xtick.color': '#344054', 'ytick.color': '#344054',
    'savefig.facecolor': 'white'
})
NAVY = '#183B56'; TEAL = '#2A9D8F'; BLUE = '#457B9D'; CORAL = '#E76F51'; GOLD = '#E9C46A'; GREY = '#667085'; LIGHT = '#E8EEF3'; DARK = '#182230'

def finish(fig, name, dpi=260):
    path = FIGDIR/name
    fig.savefig(path, dpi=dpi, bbox_inches='tight', pad_inches=0.12)
    plt.close(fig)
    return path

# Fig 1: architecture, custom and grounded to project modules
fig, ax = plt.subplots(figsize=(13.2, 4.9))
ax.set_xlim(0, 13.2); ax.set_ylim(0, 5); ax.axis('off')
blocks = [
    (0.25, 2.65, 2.15, 1.45, '01  DỮ LIỆU', 'Cardio • Diabetes\nHypertension • NHANES-derived', '#EAF1F7', NAVY),
    (2.85, 2.65, 2.25, 1.45, '02  CỔNG KIỂM TOÁN', 'Schema • Missingness\nDuplicates • Label validity\nLeakage audit', '#E9F5F2', TEAL),
    (5.55, 2.65, 2.35, 1.45, '03  ĐÁNH GIÁ MÔ HÌNH', 'Full / Screening\nNested CV • Baselines\nNadeau–Bengio + Holm', '#EEF2FA', BLUE),
    (8.35, 2.65, 2.15, 1.45, '04  TRUSTWORTHY AI', 'Calibration • Conformal\nFairness • Robustness\nSHAP • Recourse', '#FDF2E9', CORAL),
    (10.95, 2.65, 2.0, 1.45, '05  BÁO CÁO', 'SSOT • Model cards\nDashboard • Audit trail', '#F5F2E9', '#9A6B19'),
]
for x,y,w,h,title,body,fc,ec in blocks:
    box = plt.Rectangle((x,y),w,h,facecolor=fc,edgecolor=ec,linewidth=1.5,joinstyle='round')
    ax.add_patch(box)
    ax.text(x+0.13,y+h-0.28,title,fontsize=10.2,fontweight='bold',color=ec,va='top')
    ax.text(x+0.13,y+h-0.62,body,fontsize=8.7,color=DARK,va='top',linespacing=1.25)
for x1,x2 in [(2.4,2.82),(5.1,5.52),(7.9,8.32),(10.5,10.92)]:
    ax.annotate('',xy=(x2,3.36),xytext=(x1,3.36),arrowprops=dict(arrowstyle='-|>',lw=1.6,color=GREY))
# parallel tracks under audit/model blocks
ax.add_patch(plt.Rectangle((2.85,0.75),4.95,0.95,facecolor='#F7F9FB',edgecolor='#AAB7C4',linewidth=1.1))
ax.text(3.05,1.42,'HAI KỊCH BẢN ĐẦU VÀO',fontsize=9,fontweight='bold',color=NAVY)
ax.text(3.05,1.08,'Full: đặc trưng đầy đủ  |  Screening: chỉ biến sàng lọc',fontsize=9,color=DARK)
ax.annotate('',xy=(4.95,2.62),xytext=(4.95,1.72),arrowprops=dict(arrowstyle='-|>',lw=1.3,color=GREY))
ax.add_patch(plt.Rectangle((8.35,0.75),4.6,0.95,facecolor='#F7F9FB',edgecolor='#AAB7C4',linewidth=1.1))
ax.text(8.55,1.42,'NGUYÊN TẮC DIỄN GIẢI',fontsize=9,fontweight='bold',color=CORAL)
ax.text(8.55,1.08,'Dự báo ≠ chẩn đoán  |  Giải thích ≠ nhân quả',fontsize=9,color=DARK)
ax.annotate('',xy=(9.5,2.62),xytext=(9.5,1.72),arrowprops=dict(arrowstyle='-|>',lw=1.3,color=GREY))
ax.text(6.6,4.55,'KIẾN TRÚC NGHIÊN CỨU Y_te_v2',ha='center',fontsize=15,fontweight='bold',color=NAVY)
ax.text(6.6,4.2,'Từ kiểm toán dữ liệu đến ước lượng hiệu năng và kiểm soát bất định',ha='center',fontsize=10,color=GREY)
fig.tight_layout()
fig1=finish(fig,'fig1_framework.png')

# Fig 2: Dataset Health Score
labels=['Cardio','Diabetes','Hypertension\n(Kaggle)','NHANES-derived']
scores=[100,77.5,65,66.7]
fig,ax=plt.subplots(figsize=(8.8,4.1))
y=np.arange(len(labels))
cols=[TEAL,BLUE,CORAL,GOLD]
bars=ax.barh(y,scores,color=cols,height=.58)
ax.set_yticks(y,labels); ax.invert_yaxis(); ax.set_xlim(0,110); ax.set_xlabel('Dataset Health Score (điểm / 100)')
ax.set_title('Điểm kiểm toán dữ liệu theo bộ quy tắc nội bộ',loc='left',fontweight='bold',color=NAVY,pad=12)
ax.axvline(80,color=GREY,ls='--',lw=1,label='Mốc tham chiếu 80 (không phải chuẩn bên ngoài)')
ax.grid(axis='x',color=LIGHT,lw=.8); ax.set_axisbelow(True)
for b,s in zip(bars,scores): ax.text(s+1,b.get_y()+b.get_height()/2,f'{s:.1f}',va='center',fontweight='bold',fontsize=9)
ax.spines[['top','right','left']].set_visible(False); ax.legend(frameon=False,loc='lower right',fontsize=8)
fig.tight_layout(); fig2=finish(fig,'fig2_health_score.png')

# Fig 3: defining-feature univariate AUC evidence
feat_data=[
 ('Cardio: ap_hi',.7514,NAVY),('Cardio: ap_lo',.6910,NAVY),
 ('Diabetes: HbA1c',.8390,BLUE),('Diabetes: glucose',.7830,BLUE),
 ('Hypertension Kaggle: SBP',.5017,CORAL),('Hypertension Kaggle: DBP',.5013,CORAL),
 ('NHANES-derived: SBP*',.9350,TEAL),('NHANES-derived: DBP*',.8020,TEAL),
]
fig,ax=plt.subplots(figsize=(9.3,4.8))
y=np.arange(len(feat_data))
for i,(lab,val,col) in enumerate(feat_data):
    ax.hlines(i,.45,val,color=col,lw=3,alpha=.4)
    ax.scatter(val,i,s=68,color=col,edgecolor='white',linewidth=0.8,zorder=3)
    ax.text(val+.009,i,f'{val:.3f}',va='center',fontsize=8.5,fontweight='bold',color=col)
ax.axvline(.5,color=CORAL,ls='--',lw=1.3,label='AUC = 0,50 (không phân biệt)')
ax.set_yticks(y,[x[0] for x in feat_data]); ax.invert_yaxis(); ax.set_xlim(.45,1.03); ax.set_xlabel('AUC đơn biến so với nhãn nguồn')
ax.set_title('Tính nhất quán giữa nhãn và biến định nghĩa',loc='left',fontweight='bold',color=NAVY,pad=12)
ax.grid(axis='x',color=LIGHT,lw=.8); ax.set_axisbelow(True); ax.spines[['top','right','left']].set_visible(False); ax.legend(frameon=False,loc='lower right',fontsize=8)
ax.text(.455,8.45,'* NHANES: nhãn được suy ra trực tiếp từ SBP/DBP; AUC cao là điều dự kiến, không phải xác nhận độc lập.',fontsize=8.2,color=GREY,va='top')
fig.tight_layout(); fig3=finish(fig,'fig3_label_validity.png')

# Fig 4: baseline value added comparisons
base_rows=[
 ('Cardio – Full',.6686,.8016,+.1330,NAVY),
 ('Cardio – Screening',.6686,.7908,+.1222,NAVY),
 ('Diabetes – Full†',.8125,.9787,+.1662,BLUE),
 ('Diabetes – Screening',.8125,.8302,+.0177,BLUE),
 ('Hypertension – Kaggle',.5010,.4990,-.0020,CORAL),
 ('Hypertension – NHANES-derived',.7003,.7270,+.0267,TEAL),
]
fig,ax=plt.subplots(figsize=(9.6,4.8))
y=np.arange(len(base_rows))
for i,(lab,b,m,d,c) in enumerate(base_rows):
    ax.plot([b,m],[i,i],color=c,lw=2.5,alpha=.68,zorder=1)
    ax.scatter(b,i,s=58,color='#B8C3CC',edgecolor='white',linewidth=.8,zorder=3,label='Age + BMI' if i==0 else None)
    ax.scatter(m,i,s=70,color=c,edgecolor='white',linewidth=.8,zorder=3,label='Nested-selected' if i==0 else None)
    sign='+' if d>=0 else ''
    ax.text(max(b,m)+.012,i,f'Δ {sign}{d:.3f}',va='center',fontsize=8.7,fontweight='bold',color=c)
ax.set_yticks(y,[r[0] for r in base_rows]); ax.invert_yaxis(); ax.set_xlim(.43,1.04); ax.set_xlabel('ROC-AUC')
ax.set_title('Giá trị tăng thêm so với baseline Age + BMI',loc='left',fontweight='bold',color=NAVY,pad=12)
ax.grid(axis='x',color=LIGHT,lw=.8); ax.set_axisbelow(True); ax.spines[['top','right','left']].set_visible(False)
ax.legend(frameon=False,loc='lower right')
ax.text(.435,6.0,'† Diabetes Full chứa HbA1c/glucose gần định nghĩa nhãn: ΔAUC không được diễn giải là giá trị phát hiện sớm.',fontsize=8.1,color=GREY,va='top')
fig.tight_layout(); fig4=finish(fig,'fig4_baseline_value.png')

# Fig 5: AUC full vs screening and 95% CIs
auc_items=[
 ('Cardio – Full',.8016,.7976,.8056,NAVY),('Cardio – Screening',.7908,.7863,.7953,BLUE),
 ('Diabetes – Full',.9787,.9774,.9800,CORAL),('Diabetes – Screening',.8302,.8251,.8353,BLUE),
 ('Hypertension – Kaggle',.4990,.4944,.5035,CORAL),('NHANES-derived',.7270,.7118,.7423,TEAL)
]
fig,ax=plt.subplots(figsize=(9.3,4.65))
y=np.arange(len(auc_items))
for i,(lab,val,lo,hi,col) in enumerate(auc_items):
    ax.errorbar(val,i,xerr=[[val-lo],[hi-val]],fmt='o',ms=7,color=col,ecolor=col,capsize=3,lw=1.8)
    ax.text(hi+.009,i,f'{val:.4f}',va='center',fontsize=8.4,fontweight='bold',color=col)
ax.axvline(.5,color=GREY,ls='--',lw=1)
ax.set_yticks(y,[x[0] for x in auc_items]); ax.invert_yaxis(); ax.set_xlim(.44,1.03); ax.set_xlabel('ROC-AUC (95% CI hiệu chỉnh Nadeau–Bengio)')
ax.set_title('Phân biệt trên Repeated Nested Cross-Validation',loc='left',fontweight='bold',color=NAVY,pad=12)
ax.grid(axis='x',color=LIGHT,lw=.8); ax.set_axisbelow(True); ax.spines[['top','right','left']].set_visible(False)
fig.tight_layout(); fig5=finish(fig,'fig5_auc_results.png')

# Fig 6: Conformal coverage + uncertainty proportions
conf_order=[
 ('Cardio – Full', 'cardio'),('Cardio – Screening','cardio_screening'),
 ('Diabetes – Full','diabetes'),('Diabetes – Screening','diabetes_screening'),
 ('NHANES-derived','hypertension_nhanes'),('Hypertension Kaggle','hypertension')]
conf_data=[]
for label,key in conf_order:
 d=json.loads((BASE/'reports/experiments/split_conformal'/f'{key}_split_conformal.json').read_text(encoding='utf-8'))
 t=d['independent_test']
 conf_data.append((label,t['coverage'],t['coverage_clopper_pearson_95'][0],t['coverage_clopper_pearson_95'][1],t['frac_uncertain'],t['frac_singleton'],t['frac_empty'],t['n']))
fig,ax=plt.subplots(figsize=(9.4,4.85))
y=np.arange(len(conf_data))
for i,(lab,cov,lo,hi,unc,sing,empty,n) in enumerate(conf_data):
    ax.errorbar(cov*100,i,xerr=[[(cov-lo)*100],[(hi-cov)*100]],fmt='o',color=NAVY,capsize=3,lw=1.7,ms=7)
    txt=f'Coverage {cov*100:.2f}%  |  uncertain {unc*100:.1f}%'
    if empty>0: txt += f'  |  empty {empty*100:.1f}%'
    ax.text(hi*100+0.2,i,txt,va='center',fontsize=7.8,color=DARK)
ax.axvline(90,color=CORAL,ls='--',lw=1.4,label='Mức phủ mục tiêu 90%')
ax.set_yticks(y,[x[0] for x in conf_data]); ax.invert_yaxis(); ax.set_xlim(84,105); ax.set_xlabel('Empirical coverage trên test split (%)')
ax.set_title('Split Conformal: độ phủ và tỷ lệ dự báo cần xem xét',loc='left',fontweight='bold',color=NAVY,pad=12)
ax.grid(axis='x',color=LIGHT,lw=.8); ax.set_axisbelow(True); ax.spines[['top','right','left']].set_visible(False); ax.legend(frameon=False,loc='lower right')
fig.tight_layout(); fig6=finish(fig,'fig6_conformal.png')

# Fig 7: fairness EOD group differences
fair_rows=[('Cardio',.006,.335),('Diabetes',.032,.258),('Hypertension Kaggle',.041,.078),('NHANES-derived',.098,.749)]
fig,ax=plt.subplots(figsize=(8.7,4.2))
y=np.arange(len(fair_rows)); h=.32
ax.barh(y-h/2,[r[1]*100 for r in fair_rows],h,color=TEAL,label='Giới tính')
ax.barh(y+h/2,[r[2]*100 for r in fair_rows],h,color=CORAL,label='Nhóm tuổi')
ax.set_yticks(y,[r[0] for r in fair_rows]); ax.invert_yaxis(); ax.set_xlabel('Equal Opportunity Difference – chênh lệch TPR (điểm %)')
ax.set_title('Khoảng cách theo nhóm tại ngưỡng phân loại 0,5',loc='left',fontweight='bold',color=NAVY,pad=12)
ax.grid(axis='x',color=LIGHT,lw=.8); ax.set_axisbelow(True); ax.spines[['top','right','left']].set_visible(False)
for bars in ax.containers:
    ax.bar_label(bars,fmt='%.1f',padding=3,fontsize=8)
ax.legend(frameon=False,loc='upper right',ncol=1); fig.tight_layout(); fig7=finish(fig,'fig7_fairness.png')

# Fig 8: robustness cardio
base_auc=cardio_rob['baseline_test_auc']
noise=cardio_rob['random_noise']; miss=cardio_rob['missingness_mcar']
noise_x=[0]+[pct(x['sigma_x_sd']) for x in noise]
noise_y=[base_auc]+[x['auc_mean'] for x in noise]
miss_x=[0]+[pct(x['missing_rate']) for x in miss]
miss_y=[base_auc]+[x['auc_mean'] for x in miss]
fig,ax=plt.subplots(figsize=(8.5,4.15))
ax.plot(noise_x,noise_y,marker='o',lw=2.2,color=BLUE,label='Nhiễu Gaussian (σ theo SD đặc trưng)')
ax.plot(miss_x,miss_y,marker='s',lw=2.2,color=CORAL,label='Thiếu dữ liệu MCAR')
ax.set_xlabel('Mức tác động mô phỏng (%)'); ax.set_ylabel('ROC-AUC')
ax.set_title('Độ nhạy của mô hình Cardio Full với nhiễu và thiếu dữ liệu',loc='left',fontweight='bold',color=NAVY,pad=12)
ax.set_xlim(-1,42); ax.set_ylim(.73,.81); ax.grid(color=LIGHT,lw=.8); ax.spines[['top','right']].set_visible(False); ax.legend(frameon=False,loc='lower left')
ax.text(24,.738,'Một test split của mô hình đóng băng; không đại diện cho drift thực tế.',fontsize=8,color=GREY)
fig.tight_layout(); fig8=finish(fig,'fig8_robustness.png')

# Fig 9: group CV delta
fig,ax=plt.subplots(figsize=(8.9,4.2))
rows=group_cv['results']
labels=[('Cardio – Full'),('Cardio – Screening'),('Diabetes – Full'),('Diabetes – Screening')]
for i,r in enumerate(rows):
    delta=r['delta_oof_auc_group_minus_std']
    x=delta*1000
    col=TEAL if abs(delta)<.001 else CORAL
    ax.scatter(x,i,s=80,color=col,zorder=3)
    ax.hlines(i,0,x,color=col,lw=2)
    ax.text(x+0.018,i-0.18,f'{delta:+.5f}',va='center',fontsize=8.2,fontweight='bold',zorder=4)
ax.axvline(0,color=GREY,lw=1)
ax.set_yticks(np.arange(len(rows)),labels); ax.set_ylim(3.5,-0.5); ax.set_xlim(-0.26,0.14); ax.set_xlabel('Δ ROC-AUC = Group CV − Stratified CV (×10⁻³)')
ax.set_title('Kiểm tra chia nhóm theo vector đặc trưng trùng/lặp',loc='left',fontweight='bold',color=NAVY,pad=12)
ax.grid(axis='x',color=LIGHT,lw=.8); ax.set_axisbelow(True); ax.spines[['top','right','left']].set_visible(False)
fig.tight_layout(); fig9=finish(fig,'fig9_group_cv.png')

# Fig 10: composite source SHAP figures side-by-side at original resolution
im1=Image.open(BASE/'images/cardio_shap_summary_v2.png').convert('RGB')
im2=Image.open(BASE/'images/diabetes_shap_summary_v2.png').convert('RGB')
# scale equal height and concatenate with light background; no re-labelling of raw content
hgt=760
imgs=[]
for im in [im1,im2]:
    w=round(im.width*hgt/im.height)
    imgs.append(im.resize((w,hgt),Image.Resampling.LANCZOS))
canvas=Image.new('RGB',(sum(i.width for i in imgs)+50,hgt+20),'white')
canvas.paste(imgs[0],(0,10)); canvas.paste(imgs[1],(imgs[0].width+50,10))
fig10=FIGDIR/'fig10_shap_comparison.png'; canvas.save(fig10,dpi=(220,220))

# ---------- DOCX helpers ----------
NAVY_RGB = '183B56'; TEAL_RGB='2A9D8F'; LIGHT_RGB='EAF1F7'; GREY_RGB='667085'; WHITE='FFFFFF'; DARK_RGB='182230'; PALE='F6F8FA'; CORAL_RGB='E76F51'

def set_cell_shading(cell, fill):
    tcPr=cell._tc.get_or_add_tcPr(); shd=tcPr.find(qn('w:shd'))
    if shd is None: shd=OxmlElement('w:shd'); tcPr.append(shd)
    shd.set(qn('w:fill'),fill)

def set_cell_border(cell, **kwargs):
    tc=cell._tc; tcPr=tc.get_or_add_tcPr(); borders=tcPr.first_child_found_in('w:tcBorders')
    if borders is None: borders=OxmlElement('w:tcBorders'); tcPr.append(borders)
    for edge in ('top','left','bottom','right','insideH','insideV'):
        if edge in kwargs:
            tag='w:{}'.format(edge); element=borders.find(qn(tag))
            if element is None: element=OxmlElement(tag); borders.append(element)
            for key,val in kwargs[edge].items(): element.set(qn('w:'+key),str(val))

def set_repeat_table_header(row):
    trPr=row._tr.get_or_add_trPr(); tblHeader=OxmlElement('w:tblHeader'); tblHeader.set(qn('w:val'),'true'); trPr.append(tblHeader)

def prevent_row_split(row):
    trPr=row._tr.get_or_add_trPr(); cant=OxmlElement('w:cantSplit'); trPr.append(cant)

def set_cell_margins(cell, top=70, start=80, bottom=70, end=80):
    tc=cell._tc; tcPr=tc.get_or_add_tcPr(); tcMar=tcPr.first_child_found_in('w:tcMar')
    if tcMar is None: tcMar=OxmlElement('w:tcMar'); tcPr.append(tcMar)
    for m,v in [('top',top),('start',start),('bottom',bottom),('end',end)]:
        node=tcMar.find(qn('w:'+m))
        if node is None: node=OxmlElement('w:'+m); tcMar.append(node)
        node.set(qn('w:w'),str(v)); node.set(qn('w:type'),'dxa')

def set_font(run, size=13, bold=None, italic=None, color='000000', name='Times New Roman'):
    run.font.name=name; run._element.rPr.rFonts.set(qn('w:eastAsia'),name)
    run.font.size=Pt(size)
    if bold is not None: run.bold=bold
    if italic is not None: run.italic=italic
    run.font.color.rgb=RGBColor.from_string(color)
    return run

def set_para(p, align=WD_ALIGN_PARAGRAPH.JUSTIFY, before=0, after=4, line=1.15, keep=False):
    p.alignment=align
    pf=p.paragraph_format; pf.space_before=Pt(before); pf.space_after=Pt(after); pf.line_spacing=line
    if keep: pf.keep_with_next=True
    return p

def add_p(doc, text='', bold_prefix=None, align=WD_ALIGN_PARAGRAPH.JUSTIFY, size=13, before=0, after=4, italic=False, color='000000', keep=False):
    p=doc.add_paragraph(); set_para(p,align,before,after,1.15,keep)
    if bold_prefix and text.startswith(bold_prefix):
        r=p.add_run(bold_prefix); set_font(r,size,bold=True,color=color)
        r=p.add_run(text[len(bold_prefix):]); set_font(r,size,italic=italic,color='000000')
    else:
        r=p.add_run(text); set_font(r,size,italic=italic,color=color)
    return p

def add_heading(doc, text, level=1):
    p=doc.add_paragraph(); set_para(p,WD_ALIGN_PARAGRAPH.LEFT, before=8 if level==1 else 5, after=4, line=1.0, keep=True)
    r=p.add_run(text)
    set_font(r,14 if level==1 else 13,bold=True,italic=(level==2),color=NAVY_RGB)
    return p

def add_caption(doc, text, kind='fig'):
    p=doc.add_paragraph(); set_para(p,WD_ALIGN_PARAGRAPH.CENTER,before=2,after=6,line=1.0,keep=True)
    r=p.add_run(text); set_font(r,11,italic=False,color='333333')
    return p

def add_figure(doc, path, caption, width=15.2):
    p=doc.add_paragraph(); set_para(p,WD_ALIGN_PARAGRAPH.CENTER,before=2,after=0,line=1.0,keep=True)
    p.add_run().add_picture(str(path),width=Cm(width))
    add_caption(doc,caption)

def add_table(doc, headers, rows, widths=None, font=10.0, header_font=10.0, center_cols=None):
    center_cols=set(center_cols or [])
    t=doc.add_table(rows=1,cols=len(headers)); t.alignment=WD_TABLE_ALIGNMENT.CENTER; t.autofit=False
    tPr=t._tbl.tblPr
    # remove vertical borders; use subtle horizontal rules
    for ri,rowdata in enumerate([headers]+rows):
        row=t.rows[0] if ri==0 else t.add_row()
        prevent_row_split(row)
        if ri==0: set_repeat_table_header(row)
        for ci,val in enumerate(rowdata):
            cell=row.cells[ci]; cell.vertical_alignment=WD_CELL_VERTICAL_ALIGNMENT.CENTER
            if widths: cell.width=Cm(widths[ci])
            set_cell_margins(cell)
            p=cell.paragraphs[0]; set_para(p,WD_ALIGN_PARAGRAPH.CENTER if (ri==0 or ci in center_cols) else WD_ALIGN_PARAGRAPH.LEFT,0,0,1.0)
            r=p.add_run(str(val)); set_font(r,header_font if ri==0 else font,bold=(ri==0),color=WHITE if ri==0 else DARK_RGB)
            if ri==0: set_cell_shading(cell,NAVY_RGB)
            elif ri%2==0: set_cell_shading(cell,'F4F7F9')
            border={'bottom':{'val':'single','sz':'5','color':'D7DEE5'}}
            if ri==0: border={'bottom':{'val':'single','sz':'10','color':NAVY_RGB}}
            set_cell_border(cell,**border)
    # set table indent and width
    return t

def add_note(doc, label, text):
    p=doc.add_paragraph(); set_para(p,WD_ALIGN_PARAGRAPH.JUSTIFY,before=2,after=5,line=1.1)
    r=p.add_run(label+' '); set_font(r,10.5,bold=True,color=NAVY_RGB)
    r=p.add_run(text); set_font(r,10.5,italic=True,color='475467')
    return p

def add_bullet(doc,text,level=0):
    p=doc.add_paragraph(style='List Bullet' if level==0 else 'List Bullet 2'); set_para(p,WD_ALIGN_PARAGRAPH.JUSTIFY,after=2,line=1.13)
    for r in p.runs: set_font(r,12.5)
    if not p.runs: set_font(p.add_run(text),12.5)
    else: p.runs[0].text=text
    return p

def add_page_number(paragraph):
    paragraph.alignment=WD_ALIGN_PARAGRAPH.CENTER
    run=paragraph.add_run()
    fldChar1=OxmlElement('w:fldChar'); fldChar1.set(qn('w:fldCharType'),'begin')
    instrText=OxmlElement('w:instrText'); instrText.set(qn('xml:space'),'preserve'); instrText.text=' PAGE '
    fldChar2=OxmlElement('w:fldChar'); fldChar2.set(qn('w:fldCharType'),'end')
    run._r.append(fldChar1); run._r.append(instrText); run._r.append(fldChar2)
    set_font(run,9,color=GREY_RGB)

# ---------- Document creation ----------
doc=Document()
sec=doc.sections[0]
sec.page_width=Cm(21); sec.page_height=Cm(29.7)
sec.left_margin=Cm(3); sec.right_margin=Cm(2); sec.top_margin=Cm(2); sec.bottom_margin=Cm(2)
sec.header_distance=Cm(0.85); sec.footer_distance=Cm(0.9)

# default and styles
styles=doc.styles
normal=styles['Normal']; normal.font.name='Times New Roman'; normal._element.rPr.rFonts.set(qn('w:eastAsia'),'Times New Roman'); normal.font.size=Pt(13)
normal.paragraph_format.line_spacing=1.15; normal.paragraph_format.space_after=Pt(4)
for st in ['List Bullet','List Bullet 2']:
    styles[st].font.name='Times New Roman'; styles[st]._element.rPr.rFonts.set(qn('w:eastAsia'),'Times New Roman'); styles[st].font.size=Pt(12.5)

# Header/footer
header=sec.header.paragraphs[0]; header.alignment=WD_ALIGN_PARAGRAPH.CENTER
r=header.add_run('AIESI 2027  |  UNETI  |  BẢN THẢO NGHIÊN CỨU'); set_font(r,9,bold=True,color=GREY_RGB)
# subtle header bottom border
pPr=header._p.get_or_add_pPr(); pBdr=OxmlElement('w:pBdr'); bottom=OxmlElement('w:bottom'); bottom.set(qn('w:val'),'single'); bottom.set(qn('w:sz'),'5'); bottom.set(qn('w:space'),'4'); bottom.set(qn('w:color'),'CAD3DC'); pBdr.append(bottom); pPr.append(pBdr)
footer=sec.footer.paragraphs[0]; add_page_number(footer)

# Title block
p=doc.add_paragraph(); set_para(p,WD_ALIGN_PARAGRAPH.CENTER,before=7,after=4,line=1.0,keep=True)
r=p.add_run('Y_te_v2: KIỂM TOÁN ĐỘ TIN CẬY TRONG HỌC MÁY\nY TẾ ĐA BỘ DỮ LIỆU VÀ ĐÁNH GIÁ SAI LỆCH'); set_font(r,16,bold=True,color=NAVY_RGB)
p=doc.add_paragraph(); set_para(p,WD_ALIGN_PARAGRAPH.CENTER,after=7,line=1.0,keep=True)
r=p.add_run('Đánh giá hồi cứu về chất lượng dữ liệu, giá trị tăng thêm, bất định và công bằng'); set_font(r,12,italic=True,color=GREY_RGB)
p=doc.add_paragraph(); set_para(p,WD_ALIGN_PARAGRAPH.CENTER,after=2,line=1.0,keep=True)
r=p.add_run('[Họ và tên tác giả]¹'); set_font(r,12,bold=True)
p=doc.add_paragraph(); set_para(p,WD_ALIGN_PARAGRAPH.CENTER,after=2,line=1.0,keep=True)
r=p.add_run('¹ Khoa Công nghệ Thông tin, Trường Đại học Kinh tế – Kỹ thuật Công nghiệp, Việt Nam'); set_font(r,11)
p=doc.add_paragraph(); set_para(p,WD_ALIGN_PARAGRAPH.CENTER,after=7,line=1.0,keep=True)
r=p.add_run('Tác giả liên hệ: [Bổ sung email]'); set_font(r,10.5,color=GREY_RGB)

# Abstract
p=doc.add_paragraph(); set_para(p,WD_ALIGN_PARAGRAPH.LEFT,before=3,after=2,line=1.0,keep=True)
r=p.add_run('Tóm tắt'); set_font(r,12,bold=True,color=NAVY_RGB)
abstract=(
'Nghiên cứu trình bày Y_te_v2, một khung học máy y tế đa bộ dữ liệu đặt trọng tâm vào kiểm toán chất lượng dữ liệu, tính hợp lệ nhãn và nguy cơ sai lệch trước khi diễn giải hiệu năng. Bốn bộ dữ liệu gồm Cardio, Diabetes, Hypertension Kaggle và NHANES-derived được đánh giá bằng Repeated Nested Cross-Validation, ba baseline đơn giản, kiểm định ghép cặp Nadeau–Bengio và hiệu chỉnh Holm, cùng các phân tích calibration, Split Conformal Prediction, fairness, robustness và SHAP. ROC-AUC của các cấu hình legacy_v2 lần lượt là 0,8016 (Cardio Full), 0,7908 (Cardio Screening), 0,9787 (Diabetes Full), 0,8302 (Diabetes Screening), 0,4990 (Hypertension Kaggle) và 0,7270 (NHANES-derived). So với Age+BMI Logistic Regression, chênh lệch AUC là +0,1330 ở Cardio Full, +0,1222 ở Cardio Screening, +0,0177 ở Diabetes Screening, −0,0020 ở Hypertension Kaggle và +0,0267 ở NHANES-derived. AUC Diabetes Full cao (+0,1662 so với baseline) nhưng HbA1c/glucose gần định nghĩa nhãn nên không được diễn giải là phát hiện sớm. Kiểm toán độ nhạy làm sạch strict_v3 phát hiện 11 bản ghi trùng phát sinh sau clipping tuổi ở Diabetes và 19 phép đo huyết áp không dương trong tập NHANES-derived legacy; strict_v3 xử lý hai vấn đề này nhưng chưa được huấn luyện lại mô hình. Do đó, mọi chỉ số mô hình trong bài là snapshot legacy_v2. Kết quả nhấn mạnh rằng độ tin cậy của AI y tế phụ thuộc trước hết vào chất lượng dữ liệu và định nghĩa endpoint, không chỉ vào thuật toán.'
)
p=doc.add_paragraph(); set_para(p,WD_ALIGN_PARAGRAPH.JUSTIFY,after=4,line=1.08)
r=p.add_run(abstract); set_font(r,11.5)
p=doc.add_paragraph(); set_para(p,WD_ALIGN_PARAGRAPH.JUSTIFY,after=7,line=1.0)
r=p.add_run('Từ khóa: '); set_font(r,11,bold=True,color=NAVY_RGB)
r=p.add_run('Bất định dự báo; Bệnh tim mạch; Đái tháo đường; Đánh giá mô hình; Học máy y tế; Kiểm toán dữ liệu; Tăng huyết áp.'); set_font(r,11)

# 1 Introduction
add_heading(doc,'1. Giới thiệu',1)
add_p(doc,'Học máy trong y tế thường được giới thiệu thông qua khả năng phân biệt các nhóm bệnh hoặc ước lượng nguy cơ từ dữ liệu nhiều chiều. Tuy nhiên, chỉ số ROC-AUC cao không tự chứng minh rằng nhãn đích phản ánh đúng khái niệm bệnh, xác suất dự báo đã được hiệu chuẩn, hay mô hình có thể chuyển giao sang bệnh viện và quần thể khác. Hướng dẫn TRIPOD+AI nhấn mạnh việc báo cáo minh bạch dữ liệu, mục tiêu dự báo, quy trình phát triển và đánh giá mô hình [1]. Với nghiên cứu sinh viên, yêu cầu này đặc biệt quan trọng: một kết quả âm hoặc một bộ dữ liệu không đạt kiểm toán có thể cung cấp bằng chứng khoa học hữu ích nếu được xác định và diễn giải đúng.')
add_p(doc,'Y_te_v2 được phát triển như một khung nghiên cứu đa bộ dữ liệu cho ba nhóm vấn đề sức khỏe tim mạch – chuyển hóa. Thay vì coi mọi bộ dữ liệu là đầu vào tương đương, nghiên cứu đặt câu hỏi trước huấn luyện: dữ liệu có đủ tin cậy để diễn giải kết quả không? Sau đó mới đánh giá hiệu năng, mức tăng thêm so với baseline, độ hiệu chuẩn, bất định và sai lệch giữa các nhóm. Cách tiếp cận này phù hợp với nguyên tắc đánh giá mô hình dự báo phải xem xét cả discrimination (khả năng phân biệt) và calibration (độ phù hợp giữa xác suất dự báo và tần suất quan sát) [5].')
add_heading(doc,'1.1. Câu hỏi nghiên cứu',2)
for s in [
'RQ1. Bộ kiểm toán chất lượng và tính hợp lệ nhãn có phát hiện được dữ liệu mà kết quả dự báo không nên diễn giải theo nghĩa lâm sàng hay không?',
'RQ2. Mô hình được lựa chọn bằng nested CV có tạo ra giá trị tăng thêm so với Majority, Age-only và Age+BMI Logistic Regression hay không?',
'RQ3. Hiệu năng thay đổi thế nào giữa bộ đặc trưng đầy đủ và bộ đặc trưng sàng lọc ở Cardio và Diabetes?',
'RQ4. Mức độ tin cậy còn lại ra sao khi đánh giá hiệu chuẩn, tập dự báo conformal, công bằng theo nhóm và độ bền vững?',
'RQ5. Các giới hạn về nguồn gốc dữ liệu, nhãn, trùng vector đặc trưng và ngoại kiểm cần được công khai ở mức nào?'
]: add_bullet(doc,s)
add_heading(doc,'1.2. Đóng góp và ranh giới tuyên bố',2)
add_p(doc,'Đóng góp thứ nhất là quy trình kiểm toán kết hợp Dataset Health Score dạng heuristic (chỉ số quy tắc nội bộ) với kiểm tra tính hợp lệ nhãn dựa trên biến định nghĩa, mức liên hệ đơn biến và độ đồng thuận với quy tắc tham chiếu. Đóng góp thứ hai là giao thức so sánh baseline được định nghĩa trước và ước lượng hiệu năng bằng repeated nested CV, kèm hiệu chỉnh phương sai Nadeau–Bengio và điều chỉnh Holm [2,9]. Đóng góp thứ ba là kết hợp calibration, conformal, fairness, robustness và giải thích SHAP trong cùng một luồng kiểm toán. Nghiên cứu không tuyên bố xây dựng thiết bị chẩn đoán, không có kiểm chứng lâm sàng tiền cứu và không có cohort ngoại kiểm cùng endpoint.')

# 2 data
add_heading(doc,'2. Dữ liệu và kiểm toán nguồn',1)
add_p(doc,'Bốn tệp dữ liệu được dùng trong pipeline sau bước làm sạch do dự án thực hiện. Tổng số quan sát đưa vào mô hình là 343.986. Ba bộ dữ liệu Kaggle chưa có đủ hồ sơ tải gốc để xác minh URL chính thức, uploader, snapshot, ngày truy cập và license; các thông tin này vì vậy được ghi là chưa xác minh, không suy đoán từ tên tệp. NHANES-derived bắt nguồn từ package NHANES tổng hợp chu kỳ 2009–2010 và 2011–2012. Tệp 10.000 hàng đã qua resampling và không còn trọng số/biến thiết kế khảo sát; vì vậy không được coi là mẫu đại diện dân số hoặc ngoại kiểm độc lập cho Cardio/Diabetes [4,10].')
add_caption(doc,'Bảng 1. Quy mô và tình trạng nguồn gốc các bộ dữ liệu.')
add_table(doc,
 ['Bộ dữ liệu','Tệp thô (N × cột)','N sau pipeline','Endpoint / vai trò','Tình trạng provenance'],
 [
  ['Cardio','70.000 × 13','68.699','Nhãn cardio 0/1; benchmark hồi cứu','Một phần; quy tắc tạo tệp cleaned còn thiếu'],
  ['Diabetes','100.000 × 9','96.128','Nhãn diabetes 0/1; có HbA1c/glucose','Chưa xác minh URL, uploader, version, license'],
  ['Hypertension Kaggle','174.982 × 23','174.982','Nhãn High/Low; case study kiểm toán','Chưa xác minh nguồn và quy tắc tạo nhãn'],
  ['NHANES-derived','10.000 × 76','4.177','Nhãn dự án suy ra từ SBP/DBP','Nguồn package được ghi; license/version/access date còn thiếu'],
 ], widths=[2.5,2.3,1.7,4.4,5.0], font=9.1, header_font=9.2, center_cols={1,2})
add_note(doc,'Ghi chú.','Số quan sát sau pipeline clean được lấy từ provenance_registry.json. Cardio: tệp 70.000 hàng được chuyển thành bản cleaned 68.723 hàng, sau đó pipeline còn 68.699. Diabetes: 3.854 dòng trùng trong tệp nguồn; sau xử lý còn 96.128 quan sát. NHANES-derived chỉ gồm người trưởng thành có đủ dữ liệu đầu vào theo quy tắc dự án.')
add_heading(doc,'2.1. Phân tích độ nhạy theo chính sách làm sạch',2)
add_p(doc,'Để không làm thay đổi âm thầm các kết quả đã công bố trong kho artifact, pipeline hiện giữ hai chính sách có phiên bản. legacy_v2 tái lập cách làm sạch đã sinh ra các chỉ số ROC-AUC, calibration, conformal và fairness trong bài. strict_v3 là một phân tích độ nhạy mới, không sửa đè dữ liệu nguồn và không được dùng để gán lại hiệu năng mô hình trước khi chạy lại toàn bộ huấn luyện/đánh giá. Bảng dưới đây thể hiện tác động trên kích thước dữ liệu, không phải tác động lên hiệu năng mô hình.')
add_caption(doc,'Bảng 2. So sánh tác động làm sạch legacy_v2 và strict_v3.')
add_table(doc,
 ['Bộ dữ liệu','N legacy','N strict','Trùng legacy → strict','Thay đổi strict_v3'],
 [
  ['Cardio','68.699','68.699','0 → 0','Không thay đổi quy tắc hiện hành'],
  ['Diabetes','96.128','96.128','11 → 0','Không clip tuổi nguồn <1 thành 1'],
  ['Hypertension Kaggle','174.982','174.982','0 → 0','Không thay đổi quy tắc hiện hành'],
  ['NHANES-derived','4.177','4.158','0 → 0','Loại SBP/DBP không dương trước khi suy nhãn'],
 ], widths=[3.2,1.7,1.7,2.5,5.4], font=9.2, header_font=9.0, center_cols={1,2,3})
add_note(doc,'Diễn giải.','Diabetes raw có 911 hàng tuổi <1; sau các bộ lọc hiện tại strict_v3 giữ 910 quan sát tuổi <1 và loại bỏ 11 bản ghi trùng phát sinh do clip tuổi ở legacy_v2. Không thể kết luận các tuổi này hợp lệ lâm sàng nếu thiếu mô tả cohort. Trong 4.177 hàng NHANES-derived complete-case legacy có 19 hàng DBP=0; strict_v3 loại các hàng có SBP hoặc DBP ≤0, còn 4.158 hàng. Tỷ lệ dương tính thay đổi từ 0,3553 xuống 0,3550.')
add_heading(doc,'2.2. Kiểm toán sức khỏe dữ liệu',2)
add_p(doc,'Dataset Health Score được tính từ các thành phần về dữ liệu thiếu, trùng lặp, cân bằng lớp, sàng lọc nguy cơ leakage đơn biến, tính hợp lệ nhãn và tính nhất quán của tầm quan trọng đặc trưng. Đây là heuristic nội bộ với trọng số do nhóm nghiên cứu thiết kế, chưa phải thang đo chuẩn hóa quốc tế; điểm số chỉ dùng để hỗ trợ rà soát và không thay thế kiểm tra thành phần.')
add_figure(doc,fig2,'Hình 1. Điểm Dataset Health Score trên bốn bộ dữ liệu. Mốc 80 chỉ là đường tham chiếu trực quan, không phải chuẩn chất lượng đã được thẩm định.')
add_p(doc,'Cardio đạt 100/100 theo checklist. Diabetes đạt 77,5/100; Hypertension Kaggle đạt 65/100 và bị đánh dấu lỗi ở tính hợp lệ nhãn và tính nhất quán đặc trưng. NHANES-derived đạt 66,7/100. Điểm tổng hợp cần được đọc cùng từng chỉ báo: một bộ dữ liệu có thể có cấu trúc đầy đủ nhưng vẫn có endpoint không rõ, biến gần định nghĩa nhãn hoặc giới hạn về khả năng đại diện.')

# label validity
add_heading(doc,'2.3. Tính hợp lệ nhãn và biến định nghĩa',2)
add_p(doc,'Kiểm tra tính hợp lệ nhãn kết hợp Cohen’s d, AUC đơn biến, Mann–Whitney U và Cohen’s κ khi có quy tắc tham chiếu [8]. Mục tiêu của phép kiểm tra là phát hiện dấu hiệu không nhất quán; nó không xác định được chắc chắn nhãn nào sai hoặc cơ chế sinh nhãn ban đầu.')
add_figure(doc,fig3,'Hình 2. AUC đơn biến giữa các biến định nghĩa và nhãn nguồn. Với NHANES-derived (*), nhãn được suy ra trực tiếp từ huyết áp nên AUC cao là điều dự kiến.')
add_p(doc,'Phát hiện nổi bật nhất nằm ở Hypertension Kaggle: Systolic_BP có Cohen’s d = −0,0058, AUC = 0,5017 và Mann–Whitney p = 0,2804; Diastolic_BP có d = 0,0046, AUC = 0,5013 và p = 0,3836. Độ đồng thuận với ngưỡng tham chiếu tăng huyết áp gần bằng không (κ xấp xỉ 0). Đây là bằng chứng cho thấy nhãn High/Low trong tệp không thể hiện mối liên hệ kỳ vọng với hai biến huyết áp hiện có; không đủ căn cứ để kết luận nhãn được sinh ngẫu nhiên hoặc dữ liệu là tổng hợp. Bộ dữ liệu vì vậy chỉ được giữ như một case study về chất lượng nhãn, không phải mô hình dự báo tăng huyết áp đáng tin cậy.')
add_p(doc,'Ở Diabetes, HbA1c và glucose có liên hệ mạnh với nhãn (Cohen’s d lần lượt khoảng 1,568 và 1,652; AUC đơn biến khoảng 0,839 và 0,783), nhưng agreement với quy tắc HbA1c ≥ 6,5% khoảng 0,810 và Cohen’s κ khoảng 0,272. Nguồn không ghi rõ glucose đo lúc đói hay ngẫu nhiên và không mô tả quy tắc tạo nhãn. Do đó kết quả Diabetes Full chủ yếu phản ánh khả năng tái tạo endpoint từ các biến gần định nghĩa, không được mô tả là phát hiện sớm.')
add_p(doc,'Với NHANES-derived, nhãn được dự án dẫn xuất theo ACC/AHA 2017: SBP ≥ 130 mmHg hoặc DBP ≥ 80 mmHg [3]. Sự liên hệ mạnh giữa biến đo và nhãn là tất yếu về mặt định nghĩa; nó kiểm tra được tính nhất quán triển khai của quy tắc, không phải xác nhận độc lập độ chính xác lâm sàng. Trong 4.177 hàng complete-case của pipeline legacy_v2 có 19 bản ghi BPDiaAve = 0; đây là các phép đo không dương cần xử lý. Chính sách strict_v3 loại các bản ghi có SBP hoặc DBP ≤0, còn 4.158 hàng; các kết quả mô hình legacy chưa được tính lại trên tập này.')

# Methodology
add_heading(doc,'3. Phương pháp và kiến trúc đánh giá',1)
add_p(doc,'Y_te_v2 sử dụng pipeline cấu hình hóa, trong đó bước tiền xử lý được fit bên trong từng fold, lựa chọn mô hình diễn ra ở inner CV và ước lượng hiệu năng được lấy từ outer CV. Luồng thực nghiệm được nối với kiểm toán chất lượng, đánh giá độ tin cậy và lưu kết quả theo nguyên tắc Single Source of Truth (SSOT – một nguồn dữ liệu kết quả chuẩn).')
add_figure(doc,fig1,'Hình 3. Kiến trúc nghiên cứu Y_te_v2: từ dữ liệu đầu vào, kiểm toán, chọn mô hình đến đánh giá độ tin cậy và báo cáo có thể truy nguyên.')
add_heading(doc,'3.1. Hai chế độ đặc trưng và nhóm thuật toán',2)
add_p(doc,'Track Full sử dụng bộ đặc trưng đầy đủ theo cấu hình nghiên cứu; Track Screening loại bỏ các biến xét nghiệm/cận lâm sàng được xem là không phù hợp với kịch bản sàng lọc. Trong dự án, đối chiếu Full–Screening được triển khai cho Cardio và Diabetes. Các thuật toán so sánh gồm Logistic Regression, Random Forest, XGBoost, LightGBM và CatBoost; Hypertension Kaggle dùng cấu hình rút gọn, bỏ Random Forest do giới hạn tài nguyên. Ba baseline được đánh giá trên cùng giao thức là Majority, Age-only Logistic Regression và Age+BMI Logistic Regression.')
add_heading(doc,'3.2. Repeated Nested Cross-Validation và kiểm định',2)
add_p(doc,'Ở cấu hình RESEARCH, outer CV gồm 5 fold, inner CV gồm 3 fold; năm lần lặp được thực hiện cho Cardio Full/Screening, Diabetes Full/Screening và NHANES-derived. Hypertension Kaggle có 3 lần lặp và bốn thuật toán (không có Random Forest). Mô hình được chọn trong inner CV bằng ROC-AUC trung bình; outer fold không được dùng để chọn siêu tham số. Hiệu năng được báo cáo bằng ROC-AUC, Average Precision, Brier Score, Log Loss, F1, sensitivity, specificity, ECE và calibration slope/intercept.')
add_p(doc,'Khoảng tin cậy 95% được ước lượng bằng t-interval qua các cặp (repeat, fold), với phương sai hiệu chỉnh Nadeau–Bengio nhằm tính đến sự phụ thuộc giữa các lần chia dữ liệu [2]. Đây là xấp xỉ trong phạm vi cùng bộ dữ liệu; không thay thế kiểm tra trên cohort bên ngoài. Các cặp so sánh mô hình được định nghĩa trước, kiểm định chênh lệch AUC ghép cặp và hiệu chỉnh Holm trong từng dataset [9]. Các kết quả DeLong/McNemar cũ trên OOF được giữ ở trạng thái exploratory, không dùng để xác nhận mô hình thắng.')
add_heading(doc,'3.3. Kiểm tra trùng vector đặc trưng và Group CV',2)
add_p(doc,'Audit phát hiện các vector đặc trưng lặp giữa các fold, nổi bật ở Diabetes Screening (25,5% hàng là vector trùng theo định nghĩa hash đã dùng). Để kiểm tra mức ảnh hưởng, dự án so sánh StratifiedKFold với StratifiedGroupKFold theo hash vector đặc trưng ở bốn cấu hình có artifact. Overlap tối đa ở test fold giảm về 0 sau chia nhóm; chênh AUC OOF nằm trong khoảng −0,00023 đến +0,00007. Đây chỉ là grouping theo hash của vector đặc trưng chính xác, không phải Group CV theo mã bệnh nhân/hộ gia đình; do đó không loại bỏ near-duplicates, phụ thuộc người bệnh hoặc mọi dạng bias do dữ liệu tái sử dụng.')
add_figure(doc,fig9,'Hình 4. Chênh lệch ROC-AUC OOF giữa StratifiedGroupKFold và StratifiedKFold; giá trị gần 0 cho thấy tác động nhỏ trong bốn cấu hình đã kiểm tra.')

# Trustworthiness methods
add_heading(doc,'3.4. Đánh giá độ tin cậy và giải thích',2)
add_p(doc,'Calibration được đánh giá bằng Brier, Log Loss, ECE và reliability curve; tài liệu phương pháp nhấn mạnh rằng calibration là thuộc tính riêng, không thể suy ra chỉ từ AUC [5]. Split Conformal Prediction chia dữ liệu theo tỷ lệ 60/20/20 cho train/calibration/test; mô hình được chọn chỉ trên train, ngưỡng phân vị hữu hạn mẫu ước lượng trên calibration và coverage đo trên test [6]. Tập dự báo có thể là singleton {0} hoặc {1}, uncertain {0,1}, hoặc empty {}; tập rỗng không đồng nghĩa âm tính.')
add_p(doc,'Fairness được mô tả bằng Demographic Parity Difference, Equal Opportunity Difference, FPR và PPV theo giới tính/nhóm tuổi ở ngưỡng 0,5. Robustness được đánh giá trên một test split của mô hình đóng băng bằng nhiễu Gaussian, thiếu dữ liệu MCAR, biến đổi từng đặc trưng và dịch chuyển nhân tạo. SHAP được dùng ở mức toàn cục/cục bộ để giải thích đóng góp của đặc trưng trong dự đoán [7]; SHAP, embedding và actionable recourse không được diễn giải thành quan hệ nhân quả hay khuyến nghị điều trị.')

# Results
add_heading(doc,'4. Kết quả thực nghiệm',1)
add_heading(doc,'4.1. Hiệu năng và so sánh với baseline',2)
add_p(doc,'Bảng 3 tổng hợp kết quả chính thức từ SSOT ngày 28/11/2026. ROC-AUC đi kèm CI 95% hiệu chỉnh Nadeau–Bengio; Average Precision (AP) bổ sung thông tin khi tỷ lệ lớp dương thấp. Các chỉ số ECE và Brier được báo cáo để tránh diễn giải ROC-AUC như toàn bộ chất lượng dự báo.')
add_caption(doc,'Bảng 3. Kết quả Repeated Nested CV ở các cấu hình hiện hành.')
add_table(doc,
 ['Bộ dữ liệu / Track','ROC-AUC [CI 95%]','AP','Brier','ECE'],
 [
  ['Cardio – Full','0,8016 [0,7976; 0,8056]','0,7829','0,1804','0,0094'],
  ['Cardio – Screening','0,7908 [0,7863; 0,7953]','0,7735','0,1855','0,0097'],
  ['Diabetes – Full','0,9787 [0,9774; 0,9800]','0,8867','0,0560','0,0861'],
  ['Diabetes – Screening','0,8302 [0,8251; 0,8353]','0,3149','0,1753','0,2732'],
  ['Hypertension Kaggle','0,4990 [0,4944; 0,5035]','0,7185','0,2394','0,1755'],
  ['NHANES-derived','0,7270 [0,7118; 0,7423]','0,5491','0,2120','0,1209'],
 ], widths=[4.1,4.0,2.0,2.0,2.0], font=9.4, header_font=9.4, center_cols={1,2,3,4})
add_note(doc,'Ghi chú.','AP là Average Precision; ECE là Expected Calibration Error. Số lần lặp: 5/5 ở Cardio, Diabetes, NHANES-derived; 3/3 ở Hypertension Kaggle. CI trong bảng là CI nội bộ qua repeat/fold, không phải ngoại kiểm.')
add_figure(doc,fig5,'Hình 5. ROC-AUC và khoảng tin cậy 95% hiệu chỉnh trong sáu cấu hình hiện hành.')
add_p(doc,'Cardio cho thấy khả năng phân biệt ở mức tương đối ổn định giữa Full (0,8016) và Screening (0,7908), chênh 0,0108. Diabetes Full có AUC 0,9787 nhưng AP 0,8867 và ECE 0,0861; khi loại các biến xét nghiệm gần định nghĩa nhãn, Diabetes Screening giảm còn AUC 0,8302, AP 0,3149 và ECE 0,2732. Đây là bằng chứng trực tiếp rằng hiệu năng phụ thuộc mạnh vào định nghĩa endpoint và khả năng tiếp cận biến xét nghiệm. Hypertension Kaggle có AUC 0,4990, CI bao quanh 0,50; AP 0,7185 gần với tỷ lệ dương cao của bộ dữ liệu (71,9%), vì vậy AUC gần ngẫu nhiên không được che lấp bởi F1 0,6708 hoặc AP bề ngoài lớn.')

add_heading(doc,'4.2. Giá trị tăng thêm so với mô hình đơn giản',2)
add_p(doc,'Điểm then chốt của so sánh baseline là không chỉ hỏi “mô hình tốt nhất đạt AUC bao nhiêu” mà hỏi “việc thêm đặc trưng và độ phức tạp mô hình tạo ra bao nhiêu giá trị?”. Bảng 4 sử dụng chênh lệch AUC ghép cặp giữa nested-selected và Age+BMI Logistic Regression, kèm CI và p-value đã hiệu chỉnh Holm trong từng dataset.')
add_caption(doc,'Bảng 4. So sánh nested-selected với baseline Age+BMI Logistic Regression.')
add_table(doc,
 ['Cấu hình','Age+BMI AUC','Nested-selected AUC','ΔAUC [CI 95%]','p Holm'],
 [
  ['Cardio – Full','0,6686','0,8016','+0,1330 [0,1283; 0,1377]','1,94×10⁻²⁷'],
  ['Cardio – Screening','0,6686','0,7908','+0,1222 [0,1178; 0,1266]','3,99×10⁻²⁷'],
  ['Diabetes – Full†','0,8125','0,9787','+0,1662 [0,1619; 0,1706]','1,51×10⁻³⁰'],
  ['Diabetes – Screening','0,8125','0,8302','+0,0177 [0,0161; 0,0194]','1,77×10⁻¹⁷'],
  ['Hypertension Kaggle','0,5010','0,4990','−0,0020 [−0,0082; 0,0042]','1,000'],
  ['NHANES-derived','0,7003','0,7270','+0,0267 [0,0123; 0,0411]','0,000791'],
 ], widths=[3.5,2.0,2.3,4.5,2.1], font=9.0, header_font=9.0, center_cols={1,2,3,4})
add_note(doc,'† Cảnh báo.','Mức tăng Diabetes Full không được xem là lợi ích sàng lọc sớm vì HbA1c và glucose gần định nghĩa nhãn. So sánh là nội bộ cùng dataset, không chứng minh tổng quát hóa sang quần thể mới.')
add_figure(doc,fig4,'Hình 6. Chênh lệch AUC giữa baseline Age+BMI và quy trình nested-selected.')
add_p(doc,'Cardio là bằng chứng có ý nghĩa thực nghiệm rõ nhất về giá trị tăng thêm so với Age+BMI: ΔAUC +0,1330 ở Full và +0,1222 ở Screening. Diabetes Screening cải thiện +0,0177, có ý nghĩa thống kê theo giao thức đã định nghĩa trước nhưng mức cải thiện nhỏ về mặt thực tiễn. NHANES-derived cải thiện +0,0267. Với Hypertension Kaggle, nested-selected không vượt baseline (ΔAUC −0,0020; p Holm = 1,000), củng cố kết luận rằng mô hình phức tạp không thể bù cho endpoint thiếu nhất quán.')

add_heading(doc,'4.3. Split Conformal: độ phủ và khả năng từ chối dự đoán',2)
add_p(doc,'Ở mức phủ danh nghĩa 90%, coverage trên test split riêng dao động từ 88,88% đến 90,64%. Khoảng tin cậy Clopper–Pearson cho thấy mức độ bất định lấy mẫu, đặc biệt ở NHANES-derived với n_test = 836. Marginal coverage không bảo đảm độ phủ theo từng lớp hoặc theo nhóm dân số; giả định exchangeability cũng chỉ phù hợp trong phạm vi cùng phân phối dữ liệu, không tự động chuyển sang cohort khác [6].')
add_caption(doc,'Bảng 5. Split Conformal trên test split tách riêng (mức phủ mục tiêu 90%).')
add_table(doc,
 ['Cấu hình','Coverage [CI 95%]','n test','Singleton','Uncertain {0,1}','Empty {}'],
 [
  ['Cardio – Full','90,64 [90,14; 91,12]%','13.740','55,8%','44,2%','0,0%'],
  ['Cardio – Screening','90,31 [89,80; 90,80]%','13.740','54,5%','45,5%','0,0%'],
  ['Diabetes – Full','89,33 [88,88; 89,76]%','19.226','96,6%','0,0%','3,4%'],
  ['Diabetes – Screening','89,92 [89,49; 90,34]%','19.226','59,8%','40,2%','0,0%'],
  ['NHANES-derived','88,88 [86,55; 90,93]%','836','45,3%','54,7%','0,0%'],
  ['Hypertension Kaggle','89,97 [89,65; 90,28]%','34.997','25,8%','74,2%','0,0%'],
 ], widths=[3.4,4.0,1.7,2.0,2.5,1.8], font=8.9, header_font=8.8, center_cols={1,2,3,4,5})
add_figure(doc,fig6,'Hình 7. Coverage thực nghiệm, khoảng tin cậy và tỷ lệ tập dự báo bất định ở mức danh nghĩa 90%.')
add_p(doc,'Kết quả không chỉ nằm ở việc coverage gần 90%. Hypertension Kaggle có 74,2% tập {0,1}, tức mô hình chủ yếu không thể đưa ra một nhãn duy nhất. Diabetes Full có 96,6% singleton nhưng 3,4% tập rỗng; tập rỗng là trạng thái không có nhãn nào được chấp nhận theo ngưỡng conformal và không được hiển thị như âm tính. NHANES-derived có coverage 88,88% với CI rộng do test nhỏ; chưa đủ bằng chứng để kết luận chắc chắn mức phủ tổng thể dưới 90%.')

add_heading(doc,'4.4. Công bằng theo nhóm và độ bền vững',2)
add_p(doc,'Phân tích fairness dùng ngưỡng xác suất 0,5 cố định; EOD là khoảng cách lớn nhất về TPR giữa các nhóm. Kết quả ở Bảng 6 cho thấy chênh lệch theo nhóm tuổi lớn hơn theo giới tính ở cả bốn bộ dữ liệu. Chẳng hạn, Cardio có EOD 0,006 theo giới tính nhưng 0,335 theo nhóm tuổi; NHANES-derived lần lượt là 0,098 và 0,749. Các khoảng cách này không tự động chứng minh phân biệt đối xử: tỷ lệ bệnh nền, cỡ nhóm và sai số ước lượng khác nhau, đồng thời các tiêu chí fairness có thể xung đột.')
add_caption(doc,'Bảng 6. Equal Opportunity Difference theo giới tính và nhóm tuổi (OOF, ngưỡng 0,5).')
add_table(doc,
 ['Bộ dữ liệu','EOD – giới tính','EOD – nhóm tuổi','Diễn giải thận trọng'],
 [
  ['Cardio','0,006','0,335','Khoảng cách lớn hơn theo tuổi'],
  ['Diabetes','0,032','0,258','Khoảng cách lớn hơn theo tuổi'],
  ['Hypertension Kaggle','0,041','0,078','Cả hai thấp hơn, nhưng endpoint không hợp lệ'],
  ['NHANES-derived','0,098','0,749','Nhóm tuổi có chênh lệch rất lớn; mẫu nhỏ'],
 ], widths=[3.5,2.5,2.5,5.0], font=9.5, header_font=9.3, center_cols={1,2})
add_figure(doc,fig7,'Hình 8. So sánh chênh lệch EOD theo giới tính và nhóm tuổi. Chỉ số là mô tả tại ngưỡng cố định, không phải phán quyết công bằng tuyệt đối.')
add_p(doc,'Trong kiểm thử robustness của Cardio Full, tăng nhiễu Gaussian đến 0,3 độ lệch chuẩn làm AUC giảm khoảng 0,0127; làm thiếu dữ liệu MCAR ở mức 40% làm AUC giảm khoảng 0,0508. Dịch chuyển đồng thời các biến số +0,5 SD làm AUC giảm từ 0,8012 xuống 0,7743, mean predicted probability tăng từ 0,4972 lên 0,5893 và Brier tăng từ 0,1801 lên 0,2031. Điều này minh họa rằng khả năng xếp hạng và độ hiệu chuẩn có thể suy giảm theo các cơ chế khác nhau. Tuy nhiên, đây là mô phỏng trên một test split, không đại diện cho data drift thực tế.')
add_figure(doc,fig8,'Hình 9. Độ nhạy ROC-AUC của Cardio Full trước nhiễu Gaussian và thiếu dữ liệu MCAR.')

# Explainability
add_heading(doc,'4.5. Giải thích mô hình và biểu diễn hồ sơ',2)
p_shap=add_p(doc,'Các biểu đồ SHAP trong Hình 10 mô tả những biến mà mô hình đang sử dụng để tạo dự đoán. Ở Cardio, ap_hi, age_years, cholesterol và ap_lo nằm trong nhóm đặc trưng quan trọng; ở Diabetes, HbA1c_level và blood_glucose_level chi phối mạnh dự đoán, phù hợp với cảnh báo về endpoint gần định nghĩa. SHAP giúp kiểm tra hành vi mô hình nhưng không cho biết thay đổi một biến sẽ gây ra thay đổi kết cục bệnh [7].')
p_shap.paragraph_format.keep_together=True
add_figure(doc,fig10,'Hình 10. SHAP summary ở Cardio (trái) và Diabetes (phải), trích trực tiếp từ artifact của dự án.')
add_p(doc,'Mô-đun embedding AutoEncoder được đánh giá trên mẫu con Cardio 6.400 train/1.600 test, ba seed. MSE tái tạo trung bình của AutoEncoder là 0,0237, so với PCA 8 chiều là 0,0285; tuy nhiên Jaccard ổn định láng giềng qua seed là 0,452 và độ nhạy scaler standard–minmax là 0,110. Vì vậy embedding chỉ được xem là biểu diễn phục vụ khám phá/tra cứu tương tự, chưa có bằng chứng cho thấy các cụm tương ứng với kiểu hình sinh học đã được xác nhận.')

# Discussion
add_heading(doc,'5. Thảo luận',1)
add_heading(doc,'5.1. Phát hiện quan trọng: dữ liệu quyết định giới hạn của mô hình',2)
add_p(doc,'Kết quả tạo thành ba trường hợp đối chiếu. Thứ nhất, Cardio cho thấy mô hình nhiều đặc trưng tăng AUC đáng kể so với Age+BMI và hiệu năng Full–Screening khá gần nhau; đây là tín hiệu hồi cứu có giá trị nghiên cứu, nhưng không thay thế ngoại kiểm. Thứ hai, Diabetes Full đạt AUC rất cao, song giảm mạnh khi loại HbA1c/glucose; do nguồn không mô tả quy tắc tạo nhãn, không thể suy ra khả năng phát hiện sớm từ AUC Full. Thứ ba, Hypertension Kaggle có AUC gần 0,5, các biến huyết áp không phân biệt nhãn và mô hình không vượt baseline. Trường hợp này cho thấy đánh giá label validity trước khi huấn luyện có thể ngăn diễn giải quá mức một kết quả ML.')
add_p(doc,'Một phát hiện thực tiễn khác là calibration và conformal bổ sung thông tin mà AUC không thể hiện. Diabetes Screening có ECE 0,2732 và tỷ lệ tập bất định 40,2%; Hypertension Kaggle có 74,2% tập bất định. Ở mức triển khai nghiên cứu, các tỷ lệ này có thể được dùng làm cảnh báo “không đủ cơ sở để đưa ra nhãn đơn”, thay vì ép hệ thống trả lời chắc chắn. Tuy nhiên, conformal chỉ bảo đảm marginal coverage dưới giả định exchangeability, không đảm bảo độ phủ từng lớp hay khả năng chuyển giao sang bệnh viện khác.')
add_heading(doc,'5.2. Giới hạn và nguy cơ sai lệch',2)
for s in [
'Nguồn gốc dữ liệu: 3/4 bộ dữ liệu là nguồn Kaggle nhưng URL, uploader, phiên bản, license và ngày truy cập chưa xác minh. Riêng Cardio, quy trình tạo cardio_train_cleaned.csv còn thiếu tài liệu; đo đối chiếu cho thấy loại 1.277 hàng, đảo lại 101 cặp ap_hi/ap_lo và đổi dấu 7 giá trị huyết áp âm.',
'Endpoint: định nghĩa nhãn Cardio không được ghi trong repo; Diabetes không rõ quy tắc tạo nhãn và cách đo glucose; Hypertension Kaggle không nhất quán với SBP/DBP; NHANES-derived dùng endpoint do dự án tự dẫn xuất từ huyết áp.',
'NHANES-derived: dữ liệu package đã resample, không sử dụng trọng số và biến thiết kế khảo sát; không thể dùng để suy rộng dân số Hoa Kỳ hoặc gọi là ngoại kiểm. Có 19 hàng DBP=0 trong tập complete-case legacy; strict_v3 đã loại SBP/DBP không dương ở bước độ nhạy làm sạch, nhưng mô hình chưa được huấn luyện lại.',
'Không có locked test hoặc cohort ngoại kiểm cùng endpoint. NHANES-derived không phải ngoại kiểm của Cardio hay Diabetes vì quần thể, endpoint, thời gian và cách chọn mẫu khác nhau.',
'Khoảng tin cậy Nadeau–Bengio là xấp xỉ trên các fold/repeat từ cùng tập dữ liệu. Group CV mới chỉ có artifact cho bốn cấu hình và không loại trừ mọi phụ thuộc hoặc sai lệch do dữ liệu nguồn.',
'Fairness và robustness chỉ mang tính mô tả trên OOF hoặc một test split. Nhiễu Gaussian/MCAR không thay thế drift triển khai; SHAP, recourse và composite risk không phải bằng chứng nhân quả.',
'Kiểm thử phần mềm xác nhận các test tự động và AppTest, nhưng chưa phải xác nhận lâm sàng, thử nghiệm người dùng thực tế hay kiểm định quy định thiết bị y tế.'
]: add_bullet(doc,s)
add_heading(doc,'5.3. Lộ trình hoàn thiện trước khi nộp',2)
for s in [
'Đính kèm hồ sơ tải gốc để xác minh URL, uploader, phiên bản, ngày truy cập, license và quy tắc tạo nhãn của các bộ Kaggle; bổ sung data-cleaning specification cho Cardio.',
'Chạy lại toàn bộ Repeated Nested CV, calibration, conformal, fairness và SHAP theo strict_v3; sau đó so sánh trực tiếp legacy_v2–strict_v3 trên cùng giao thức và chỉ thay kết quả chính khi đã hoàn tất kiểm chứng.',
'Bổ sung một locked test độc lập và, nếu có thể, cohort ngoại kiểm cùng endpoint cho từng bệnh; không dùng NHANES-derived thay cho cohort ngoại kiểm của Cardio/Diabetes.',
'Hoàn thiện đánh giá baseline và fairness theo nhóm với khoảng tin cậy, phân tích prevalence, cỡ mẫu từng nhóm và kế hoạch ngưỡng được xác định trước.',
'Đối chiếu toàn bộ số liệu trong bản thảo với SSOT ở lần phát hành cuối; cung cấp mã, môi trường, manifest hash và hướng dẫn chạy lại.'
]: add_bullet(doc,s)

# Conclusion
add_heading(doc,'6. Kết luận',1)
add_p(doc,'Y_te_v2 đã hình thành một khung nghiên cứu học máy đa bộ dữ liệu có kiểm toán chất lượng và nhãn, đánh giá hiệu năng bằng Repeated Nested Cross-Validation, đối chiếu với baseline đơn giản, định lượng bất định và phân tích các khía cạnh calibration, fairness, robustness và explainability. Revision V3 bổ sung chính sách strict_v3 để kiểm soát hai vấn đề phát hiện ở Diabetes/NHANES-derived; các chỉ số mô hình hiện tại vẫn thuộc legacy_v2 và cần được huấn luyện lại theo strict_v3 trước khi kết luận về hiệu năng sau sửa dữ liệu. Kết quả Cardio cho thấy giá trị tăng thêm rõ so với Age+BMI; Diabetes cho thấy AUC cao có thể phụ thuộc mạnh vào biến gần định nghĩa nhãn; Hypertension Kaggle cho thấy mô hình phức tạp không thể khắc phục endpoint không nhất quán. Đây là kết luận khoa học trung tâm của nghiên cứu: độ tin cậy của AI y tế bắt đầu từ độ tin cậy của dữ liệu và định nghĩa kết cục, không bắt đầu từ thuật toán có AUC cao nhất.')
add_p(doc,'Ở cấp độ phần mềm, bộ regression test tập trung cho chính sách dữ liệu và pipeline liên quan đạt 42/42 trong môi trường hiện tại. Bộ test toàn dự án có lịch sử 226 passed ở bản phát hành ngày 28/11/2026; lần chạy kiểm tra lại trong môi trường hiện tại bị chặn bởi phụ thuộc tùy chọn cleanlab chưa cài đặt, vì vậy không tái xác nhận con số 226 trong môi trường này. Hệ thống hiện chỉ là research prototype (nguyên mẫu nghiên cứu), không phải thiết bị y tế và không được sử dụng để chẩn đoán, phân tầng điều trị hoặc thay thế đánh giá của nhân viên y tế.')

# Declarations
add_heading(doc,'Tuyên bố về phạm vi sử dụng',2)
add_p(doc,'Các mô hình, dashboard, điểm nguy cơ và khuyến nghị phản thực trong nghiên cứu chỉ phục vụ mục đích học thuật và minh họa phương pháp. Không sử dụng để chẩn đoán, kê đơn hoặc đưa ra quyết định điều trị. Cần có đánh giá của chuyên gia y tế, xác minh nguồn dữ liệu, kiểm chứng độc lập và phê duyệt phù hợp trước bất kỳ mục đích triển khai nào.',size=11.5)
add_heading(doc,'Tuyên bố xung đột lợi ích',2)
add_p(doc,'[Tác giả bổ sung hoặc xác nhận: không có xung đột lợi ích.]',size=11.5)
add_heading(doc,'Lời cảm ơn',2)
add_p(doc,'[Bổ sung đơn vị hướng dẫn, nguồn hỗ trợ hoặc mã số đề tài nếu có.]',size=11.5)

# References
add_heading(doc,'Tài liệu tham khảo',1)
refs=[
'[1] G. S. Collins, K. G. M. Moons, P. Dhiman, et al., “TRIPOD+AI statement: updated guidance for reporting clinical prediction models that use regression or machine learning methods,” BMJ, vol. 385, e078378, 2024, doi: 10.1136/bmj-2023-078378.',
'[2] C. Nadeau and Y. Bengio, “Inference for the generalization error,” Machine Learning, vol. 52, pp. 239–281, 2003, doi: 10.1023/A:1024068626366.',
'[3] P. K. Whelton, R. M. Carey, W. S. Aronow, et al., “2017 ACC/AHA guideline for the prevention, detection, evaluation, and management of high blood pressure in adults,” Hypertension, vol. 71, no. 6, pp. e13–e115, 2018, doi: 10.1161/HYP.0000000000000065.',
'[4] R. Pruim, N. J. Horton, and D. Kaplan, NHANES: Data from the US National Health and Nutrition Examination Study, R package, 2023. Available: https://cran.r-project.org/package=NHANES.',
'[5] B. Van Calster, D. J. McLernon, M. van Smeden, L. Wynants, and E. W. Steyerberg, “Calibration: the Achilles heel of predictive analytics,” BMC Medicine, vol. 17, art. 230, 2019, doi: 10.1186/s12916-019-1466-7.',
'[6] V. Vovk, A. Gammerman, and G. Shafer, Algorithmic Learning in a Random World, 1st ed. New York: Springer, 2005, doi: 10.1007/b106715.',
'[7] S. M. Lundberg and S.-I. Lee, “A unified approach to interpreting model predictions,” in Advances in Neural Information Processing Systems 30, 2017, pp. 4765–4774.',
'[8] J. Cohen, “A coefficient of agreement for nominal scales,” Educational and Psychological Measurement, vol. 20, no. 1, pp. 37–46, 1960, doi: 10.1177/001316446002000104.',
'[9] S. Holm, “A simple sequentially rejective multiple test procedure,” Scandinavian Journal of Statistics, vol. 6, no. 2, pp. 65–70, 1979.',
'[10] Centers for Disease Control and Prevention, National Center for Health Statistics, “Guidelines for high quality analyses of NHANES data.” Available: https://wwwn.cdc.gov/Nchs/Nhanes/QualityAnalysesGuidelines.aspx (accessed 29 Nov. 2026).'
]
italic_terms = [
    'BMJ', 'Machine Learning', 'Hypertension',
    'NHANES: Data from the US National Health and Nutrition Examination Study',
    'BMC Medicine', 'Algorithmic Learning in a Random World',
    'Advances in Neural Information Processing Systems 30',
    'Educational and Psychological Measurement', 'Scandinavian Journal of Statistics',
    'Guidelines for high quality analyses of NHANES data'
]
for ref in refs:
    p=doc.add_paragraph(); set_para(p,WD_ALIGN_PARAGRAPH.JUSTIFY,after=3,line=1.0)
    hits=[(ref.find(term),term) for term in italic_terms if ref.find(term)>=0]
    if hits:
        pos,term=min(hits,key=lambda x:x[0])
        if pos:
            r=p.add_run(ref[:pos]); set_font(r,10.5)
        r=p.add_run(term); set_font(r,10.5,italic=True)
        tail=ref[pos+len(term):]
        if tail:
            r=p.add_run(tail); set_font(r,10.5)
    else:
        r=p.add_run(ref); set_font(r,10.5)

# Source note and artifact version
add_heading(doc,'Ghi chú về truy nguyên số liệu',2)
add_p(doc,'Số liệu mô hình được đối chiếu với reports/results/results_tables.md (sinh ngày 28/11/2026), reports/results/model_metrics.json, reports/results/conformal_results.json, reports/data_quality_report.json, reports/experiments/group_cv/summary.json, reports/experiments/repeated_nested_cv/research/*/summary.json, reports/experiments/fairness_extended/, reports/experiments/robustness_extended/ và reports/revision_v2/final_test_results.json. Phân tích độ nhạy làm sạch lấy từ reports/revision_v4/data_integrity_audit.json. Toàn bộ model metrics/conformal/fairness/robustness hiện tại được tạo dưới legacy_v2; strict_v3 chưa có model rerun. Artifact nội bộ là nguồn truy nguyên số liệu; tài liệu [1]–[10] hỗ trợ phương pháp, không thay thế provenance của dữ liệu Kaggle.',size=10.5)
add_p(doc,'Phiên bản bản thảo: Revision V3 | Ngày rà soát: 29/11/2026 | Chính sách kết quả: model artifacts = legacy_v2; strict_v3 = cleaning sensitivity audit only.',size=10.5,italic=True,color=GREY_RGB)

# metadata
doc.core_properties.title='Y_te_v2: Kiểm toán độ tin cậy trong học máy y tế đa bộ dữ liệu và đánh giá sai lệch'
doc.core_properties.subject='Bản thảo nghiên cứu AIESI 2027 – UNETI'
doc.core_properties.author='[Tác giả]'
doc.core_properties.keywords='Y_te_v2, machine learning, healthcare, data quality, conformal prediction'

OUT.parent.mkdir(parents=True, exist_ok=True)
doc.save(OUT)
print('DOCX',OUT,OUT.stat().st_size)
print('FIGURES',len(list(FIGDIR.glob('*.png'))))
