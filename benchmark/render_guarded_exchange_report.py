"""Publish the fixed-panel experiment without modifying earlier tables."""
import json
from pathlib import Path
from textwrap import wrap
from reportlab.lib.colors import HexColor
from reportlab.pdfgen.canvas import Canvas

ROOT=Path(__file__).resolve().parents[4]
STUDY=ROOT/"outputs/bridge-guarded-exchange-v10-verified"
read=lambda p:json.loads(p.read_text())
report=read(STUDY/"report.json")["panels"]
target=ROOT/"output/pdf/Bridge-RAG_Guarded_Exchange_100x4.pdf"
pdf=Canvas(str(target),pagesize=(892,690))
pdf.setTitle("Bridge RAG | Guarded evidence exchange")
names={"aalcr":"AALCR","medqa":"MedQA","aeslc":"AESLC","dart":"DART"}
baselines={"raptor":"RAPTOR","graph_entity":"Graph RAG","naive":"Naive RAG"}
quality=("ROUGE-1","ROUGE-2","ROUGE-L","BLEU","BERTScore")
arms=("baseline","v8","operation","v10")


def label(x,y,s,size=11,bold=False,right=False):
    pdf.setFont("Helvetica-Bold" if bold else "Helvetica",size)
    pdf.setFillColor(HexColor("#172b37"))
    (pdf.drawRightString if right else pdf.drawString)(x,y,s)


def line(y):
    pdf.setStrokeColor(HexColor("#758c98"))
    pdf.setLineWidth(.55)
    pdf.line(32,y,860,y)


def header(title,subtitle):
    label(32,651,title,22,True)
    label(32,627,subtitle,11)
    line(615)


def foot(n):
    line(31)
    label(32,16,"Bridge RAG   /   guarded evidence exchange",9)
    label(860,16,f"{n} / 3",9,right=True)
    pdf.showPage()


header("Benchmark results","100 original questions per benchmark   /   deepseek-v4.1-flash   /   2,800-token evidence cap")
label(32,594,"Dataset",11,True); label(105,594,"Method",11,True)
xs=(309,398,484,558,646,750,852)
for x,k in zip(xs,(*quality,"Coverage (%)","Retrieval (s)")):
    label(x,594,k,10,True,True)
line(583)
y=561
for d,p in report.items():
    for i,a in enumerate(arms):
        if not i: label(32,y,names[d],12,True)
        method={"baseline":baselines[p["baseline"]],"v8":"Parent navigation (v8)",
                "operation":"v8 + operation","v10":"Guarded exchange" }[a]
        label(105,y,method,10,bold=a=="v10")
        vals=[p["quality"][a][k] for k in quality]+[100*p["coverage"][a],p["seconds"][a]]
        for j,(x,value) in enumerate(zip(xs,vals)):
            best=j<5 and value>=max(p["quality"][b][quality[j]] for b in arms)
            label(x,y,f"{value:.1f}" if j==5 else f"{value:.4f}",10,best,True)
        y-=21
    line(y+11)
    y-=10
label(32,164,"Reading the results",13,True)
for i,t in enumerate((
    "Comparators are archived. The baseline is the method with the highest archived ROUGE-1 on that dataset. Bold marks the best quality score shown.",
    "Coverage is the fraction of reference terms absent from the question appearing in visible evidence; empty targets are excluded.",
    "Retrieval is warm, serial wall time from query encoding to final prompt assembly, including the online verifier. Final answer generation is excluded.",
    "The new arm requests a fresh final answer on every item. Identical-prompt generation variation is quantified separately on page 2.",
    "A provider-filtered final answer, if any, contributes zero to all five quality scores. Coverage and time use the retrieved prompt."
)):
    label(32,143-17*i,t,9.8)
foot(1)
header("Paired comparisons and retrieval cost","ROUGE-1 differences on the same questions   /   10,000 paired bootstrap resamples")
for x,s in [(32,"Dataset"),(117,"v10 - v8  [95% CI]"),(356,"v10 - operation  [95% CI]"),(602,"v10 - baseline  [95% CI]")]:
    label(x,593,s,11,True)
line(582)
for j,(d,p) in enumerate(report.items()):
    y=561-j*22;label(32,y,names[d],11,True)
    for x,a in [(117,"v8"),(356,"operation"),(602,"baseline")]:
        e=p["paired"][a];lo,hi=e["ci95"]
        label(x,y,f"{e['mean']:+.4f}  [{lo:+.4f}, {hi:+.4f}]",10.5)
line(480)
label(32,453,"Exchange frequency and timing",14,True)
sub=(("Dataset",32),("Judge calls",131),("Accepted",248),("Operation hits",349),("Judge s / item",466),("Retrieval p95 (s)",600),("Answer returns",743))
for s,x in sub: label(x,430,s,10,True)
line(420)
for j,(d,p) in enumerate(report.items()):
    y=399-j*21
    vals=(names[d],str(p["judge_calls"]),str(p["decisions"].get("accepted",0)),str(p["operation_hits"]),
          f"{p['verifier_mean_over_all_s']:.4f}",f"{p['seconds_p95']:.4f}",f"{p['completed']} / 100")
    for (_,x),s in zip(sub,vals):label(x,y,s,10.5)
line(324)
label(32,299,"Effect of changing evidence",14,True)
for x,s in [(32,"Dataset"),(130,"Control reproduced"),(317,"Changed prompts in matched set"),
            (566,"Paired change with unchanged answers reused")]:
    label(x,277,s,10,True)
line(265)
for j,(d,p) in enumerate(report.items()):
    y=244-j*20
    for x,s in [(32,names[d]),(130,str(p["control_matches"])+" / 100"),(317,str(p["changed_matched"])),
                (566,f"{p['controlled_effect']['mean']:+.4f}")]:
        label(x,y,s,10.5)
line(168)
for j,s in enumerate((
    "Only rows that reproduce the archived operation-only prompt enter the last comparison. Changed prompts use fresh answers; identical ones reuse",
    "the archived answer on both sides to remove repeated-generation noise. Operation binding takes precedence over a proposed exchange.",
    "The verifier sees only the query and candidate source text. At most one complete source block may be replaced; all other blocks stay verbatim.",
    "The same panels have informed development, so confidence intervals describe these items and do not constitute a held-out evaluation."
)):
    label(32,144-17*j,s,10)
foot(2)
header("MedQA evidence audit","The 16 questions identified in the v8 audit   /   zero-based question IDs")
details=read(STUDY/"medqa16_review.json")
smoke=read(STUDY/"diagnostic16/medqa/prepared.json")
for x,s in [(32,"ID"),(79,"Focus"),(292,"Diagnostic decision"),(463,"Formal decision"),(631,"v8 R1"),(729,"Operation R1"),(842,"v10 R1")]:
    label(x,594,s,10,True,x>=631)
line(584)
topics=("Diagnosis","Screening test","Drug mechanism","Ventricular enlargement","Diagnostic test",
        "Patient preference","Diagnosis with imaging","Cell and compound","Next management step","Treatment regimen",
        "Shift rules","Fetal abnormality","Expected finding","Hyperalgesia prevention","Expected finding","Urinalysis")
for j,(r,t,w) in enumerate(zip(details,topics,smoke,strict=True)):
    assert r["id"]==w["question_index"]
    y=564-j*18;label(32,y,str(r["id"]));label(79,y,t,10)
    for x,decision in [(292,w["decision"]),(463,r["decision"])]:
        status=decision["status"]; value=f"C{decision['old']} > C{decision['new']}" if status=="accepted" else status.replace("_"," ")
        label(x,y,value,10)
    for x,a in [(631,"v8"),(729,"operation"),(842,"v10")]:
        label(x,y,f"{r['rouge1'][a]:.4f}",10,right=True)
line(281)
r=next(s for s in details if s["id"]==83)
label(32,253,"Q83   /   source passage and generated answer",14,True)
notes=[
    "Source C148964 reads: Joly V et al: Remifentanil-induced postoperative hyperalgesia and its prevention with small-dose ketamine.",
    "In the prespecified pilot C148964 replaced C15932. The other 16 blocks stayed verbatim; the evidence used 2,772 tokens.",
    "Formal panel answer: "+str(r["v10_answer"]).replace("**",""),
    "Archived operation-only answer: "+str(r["operation_answer"]).replace("**",""),
    "A model judgment and three checked source quotes support each accepted exchange. These checks do not prove clinical entailment.",
]
y=230
for n in notes:
    for s in wrap(n,145):
        label(32,y,s,10);y-=15
    y-=5
foot(3)
pdf.save()
print(target)
