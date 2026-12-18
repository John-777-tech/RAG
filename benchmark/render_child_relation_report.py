"""Render the frozen paired experiment and source diagnostics."""
from pathlib import Path
import json
import textwrap

from reportlab.lib.colors import HexColor
from reportlab.pdfgen.canvas import Canvas

ROOT = Path(__file__).resolve().parents[4]
STUDY = ROOT / "outputs/bridge-child-relation-v9"
report = json.loads((STUDY / "report.json").read_text())
path = ROOT / "output/pdf/Bridge-RAG_Child_Relation_Ablations_100x4.pdf"
path.parent.mkdir(exist_ok=True, parents=True)
W,H = 890,700
pdf = Canvas(str(path), pagesize=(W,H))
pdf.setTitle("Bridge RAG | Child evidence selection and arithmetic relations")
names = dict(aalcr="AALCR", medqa="MedQA", aeslc="AESLC", dart="DART")
labels = dict(v8="v8 (archived)",control="v8 (paired replay)",relation="Child relation only",
              operation="Operation only",both="Child + operation",raptor="RAPTOR",
              graph_entity="Graph RAG",naive="Naive RAG")
metrics = ("ROUGE-1","ROUGE-2","ROUGE-L","BLEU","BERTScore")


def text(x,y,s,sz=11,bold=False,right=False,color="#172631"):
    pdf.setFont("Helvetica-Bold" if bold else "Helvetica",sz)
    pdf.setFillColor(HexColor(color))
    (pdf.drawRightString if right else pdf.drawString)(x,y,s)


def rule(y):
    pdf.setLineWidth(.45)
    pdf.setStrokeColor(HexColor("#889aa4"))
    pdf.line(32,y,W-32,y)


def title(string,sub):
    text(32,662,string,22,True)
    text(32,638,sub,11,color="#394e5c")
    rule(623)


def footer(i):
    rule(30)
    text(32,16,"Bridge RAG  /  paired retrieval study",9,color="#435866")
    text(W-32,16,str(i)+" / 3",9,right=True)
    pdf.showPage()


title("Child evidence selection on four benchmarks",
      "Original 100 questions per benchmark  |  deepseek-v4.1-flash  |  2,800-token Bridge evidence cap")
xs = [315,393,470,540,632,746,853]
text(32,604,"Dataset",11,True)
text(112,604,"Method",11,True)
for x,key in zip(xs,(*metrics,"Coverage (%)","Retrieval (s)"),strict=True):
    text(x,604,key,11,True,True)
rule(595)
y = 576
for d,p in report["panels"].items():
    for idx,a in enumerate(("baseline","v8","control","relation","operation","both")):
        if idx==0:
            text(32,y,names[d],12,True)
        text(112,y,labels[p["baseline"] if a=="baseline" else a],10.5,bold=a=="both")
        vals = [p["quality"][a][k] for k in metrics] + [100*p["coverage"][a],p["seconds"][a]]
        for j,(x,v) in enumerate(zip(xs,vals,strict=True)):
            best = j<5 and v == max(m[metrics[j]] for m in p["quality"].values())
            text(x,y,f"{v:.1f}" if j==5 else f"{v:.4f}",10.5,best,True)
        y -= 17
    rule(y+9)
    y -= 8
text(32,111,"Reading the table",11,True)
for j,s in enumerate((
    "The comparator is the archived baseline with the highest ROUGE-1 on each panel. Bold scores mark the best value shown, including ties.",
    "Coverage measures visible reference terms absent from the question. The denominator excludes empty target sets (96 / 97 / 62 / 89 eligible).",
    "Retrieval includes query encoding, candidate acquisition, selection and prompt assembly on a warm serial path. API generation is excluded.",
    "DART: one new prompt was filtered by the provider. Its quality contribution is zero in the 100-question table. See page 3 for the paired 99.")):
    text(32,95-14*j,s,10)
footer(1)
title("What changed in the paired experiment",
      "Two independent switches  |  matched per-question answers  |  10,000 paired bootstrap resamples")
for x,l in [(32,"Dataset"),(117,"Relation - replay"),(282,"Operation - replay"),(448,"Both - v8  [95% CI]"),(658,"Both - baseline  [95% CI]")]:
    text(x,597,l,11,True)
rule(587)
y=567
for d,p in report["panels"].items():
    ef = p['paired_effects']
    text(32,y,names[d],11,True)
    for x,k in [(117,"relation minus control"),(282,"operation minus control")]:
        text(x,y,f"{ef[k]['mean']:+.4f}")
    for x,k in [(448,"both minus v8"),(658,"both minus baseline")]:
        e=ef[k]
        text(x,y,f"{e['mean']:+.4f}  [{e['ci95'][0]:+.4f}, {e['ci95'][1]:+.4f}]",10)
    y -= 21
rule(y+9)
text(32,468,"Where the switches affected retrieval",14,True)
for x,l in [(32,"Dataset"),(124,"Replayed v8 prompts"),(312,"Changed by relation"),(495,"Operation bound"),(662,"Both: mean evidence tokens")]:
    text(x,444,l,10,True)
rule(435)
for i,(d,p) in enumerate(report["panels"].items()):
    y=416-i*20
    text(32,y,names[d],11,True)
    for x,s in [(124,p["archived_control_matches"]),(312,p["changed_from_control"]["relation"]),(495,p["operation_bound"])]:
        text(x,y,f"{s} / 100")
    text(662,y,f"{p['tokens']['both']:.1f}")
rule(344)
text(32,315,"Two AALCR checks",14,True)
text(32,292,"Q15",11,True)
text(85,292,"Digital Realty reported $34M out of $83M in Q1 and $37M out of $114M in Q2. All four arms returned 41% and 32%.")
text(32,269,"Q93",11,True)
text(85,269,"35% of consumers purchased, and 40% of those buyers were Gen-Z or millennials. The implied joint share is 14%.")
text(85,251,"The replay returned 40%. Each individual switch and the combined arm returned 14%.")
text(32,210,"Protocol and interpretation",14,True)
counts=report["counts"]
notes=[
    "A prompt is reused only for the same dataset, question and identical prompt fingerprint. "
    f"Across all four panels, {counts['unique']} distinct question-prompt pairs were evaluated. "
    f"{counts['v8_reuse']} reused archived completions. Of {counts['new_unique']} new requests for distinct prompts, "
    f"{counts['new_completed']} returned complete answers and {counts['filtered']} was filtered.",
    "The relation branch ranks raw child windows; structured examples use directed predicate roles. "
    "The operation branch selects verbatim operands linked by period or population and otherwise returns to the paired selector.",
    "These fixed panels have informed development. Confidence intervals quantify paired variation on these items; they do not establish performance on unseen questions."
]
y=189
for n in notes:
    for line in textwrap.wrap(n,width=147):
        text(32,y,line,10)
        y-=15
    y-=7
footer(2)
title("MedQA evidence traces and DART sensitivity",
      "The 16 diagnostic MedQA cases were identified before this run using the archived v8 evidence audit.")
traces=json.loads((STUDY/"medqa_16_shortlist.json").read_text())
paired=json.loads((STUDY/"medqa/paired.json").read_text())
topics=("Diagnosis","Screening test","Drug mechanism","Cause of enlargement","Diagnostic test",
        "Patient preference","Diagnosis with imaging","Cell and compound","Next management step",
        "Treatment regimen","Shift rules","Fetal abnormality","Expected finding",
        "Prevention of hyperalgesia","Expected finding","Urinalysis")
xs=[32,101,308,414,526,649,838]
for x,l in zip(xs,("ID","Question focus","Pool","Shortlist","Chosen chunks","Visible spans","R1 vs replay"),strict=True):
    text(x,599,l,10,True,right=x==838)
rule(589)
for j,(r,topic) in enumerate(zip(traces,topics,strict=True)):
    y=573-j*16
    text(32,y,str(r["i"]),10)
    text(101,y,topic,10)
    keys=("terms_in_pool","terms_in_shortlist","terms_in_selected_chunks","terms_in_selected_spans")
    for x,k in zip(xs[2:6],keys,strict=True):
        text(x,y,str(len(r[k])),10)
    p=paired[r["i"]]["rouge1"]
    text(838,y,f"{p['both']-p['control']:+.4f}",10,right=True)
rule(322)
text(32,306,"Counts are distinct reference terms absent from the question that appear at each stage. They measure literal overlap, not factual correctness.",10)
text(32,285,"Q83: C148964 explicitly links small-dose ketamine to prevention of postoperative hyperalgesia. It was dropped before joint scoring.",10)
text(32,269,"In a separate retrieval-only check, applying the same scorer across all 54 candidate chunks ranked C148964 in position 47.",10)
text(32,231,"DART on the 99 questions with complete answers in every arm",14,True)
text(32,210,"The same original question (ID 25) is removed from all methods for this sensitivity analysis.",10)
for x,l in zip([32,339,461,586,713,838],("Method",*metrics),strict=True):
    text(x,186,l,10,True,right=x!=32)
rule(176)
common=report["panels"]["dart"]["common_completed"]
assert common["n"]==99 and common["excluded_ids"]==[25]
for j,k in enumerate(("baseline","v8","relation","operation","both")):
    y=158-j*18
    text(32,y,labels["naive" if k=="baseline" else k],10,bold=k=="both")
    for x,m in zip([339,461,586,713,838],metrics,strict=True):
        text(x,y,f"{common['quality'][k][m]:.4f}",10,right=True)
footer(3)
pdf.save()
print(path)
