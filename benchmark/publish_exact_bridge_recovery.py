"""Independent audited report; old tables, baseline results and indexes are read-only."""
import hashlib
import json
import math
from pathlib import Path
import re
import shutil
import zipfile

ROOT=Path(__file__).resolve().parents[1]
PROJECT=ROOT.parents[2]
RUN=ROOT/'work/shared_token_recovery'
OUT=PROJECT/'outputs/bridge-exact-recovery'
QUALITY=['ROUGE-1','ROUGE-2','ROUGE-L','BLEU','BERTScore']


def read(path):return json.loads(Path(path).read_text())
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def write(path,value):Path(path).write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n')


def main():
    full=read(RUN/'full_report.json');routes=read(RUN/'routing_paired_report.json')
    ablation=read(RUN/'ablation_100_report.json');verify=read(RUN/'exact_verify_100_report.json')
    analysis=read(RUN/'paired_answer_analysis.json')
    assert all(x['passed'] for x in [full,routes,ablation,verify,analysis])
    assert len(full['datasets'])==4
    for name,value in full['source_sha256'].items():assert sha(ROOT/name)==value,name
    protected=dict(ablation['protected_sha256'],**verify['protected_sha256'])
    assert all(sha(p)==value for p,value in protected.items()),'Protected historical artifact changed'
    observations=[];reload_changes={}
    for result in routes['datasets']:
        off=read(next(x['prediction_file'] for x in result['results'] if x['mode']=='off'))
        on=read(next(x['prediction_file'] for x in result['results'] if x['mode']=='on'))
        earlier=next(x for x in full['datasets'] if x['dataset']==result['dataset'] and x['variant']=='token_no_route')
        prior={x['question']:x for x in read(earlier['prediction_file'])}
        reload_changes[result['dataset']]=sum(x['prompt_sha256']!=prior[x['question']]['prompt_sha256'] for x in off)
        assert len(off)==len(on)==100
        expected_changes=next(x['routing_changed_prompts'] for x in ablation['datasets'] if x['dataset']==result['dataset'])
        assert len(result['changed_prompt_indices'])==expected_changes
        for a,b in zip(off,on):
            assert a['question']==b['question'] and a['expected_answer']==b['expected_answer']
            if a['prompt_sha256']==b['prompt_sha256']:assert a['answer']==b['answer']
    for result in full['datasets']:
        rows=read(result['prediction_file']);serial=read(Path(result['prediction_file']).with_suffix('.serial.json'))
        manifest=read(ROOT/f"work/same_api_100/full_{result['dataset']}_100_manifest.json")
        assert len(rows)==len(serial)==100 and result['fresh_answers']==100
        assert [x['question'] for x in rows]==[x.get('prompt',x.get('question')) for x in manifest]
        assert [x['expected_answer'] for x in rows]==[x.get('answer',x.get('expected_answer')) for x in manifest]
        for answer,replay in zip(rows,serial):
            assert answer['model']==answer['response_model']=='deepseek-v4.1-flash'
            assert answer['answer'] and not answer['answer_reused']
            assert answer['prompt_sha256']==replay['prompt_sha256']
            assert answer['retrieved_sources']==replay['retrieved_sources']
            assert abs(replay['retrieval_time']-sum(replay[k] for k in ['query_embedding_time','index_search_time','context_assembly_time']))<1e-8
        assert result['metrics']['samples']==100 and all(math.isfinite(result['metrics'][k]) for k in QUALITY)
        observations.append({'dataset':result['dataset'],'variant':result['variant'],'fresh_answers':100,'prompt_and_sources_verified':100})
    tests=re.search(r'(\d+) passed', (ROOT/'work/shared_token_recovery_all_tests.log').read_text())
    assert tests
    OUT.mkdir(parents=True,exist_ok=True)
    report={'passed':True,'protocol':full,'ablation':ablation,'timing_verification':verify,'routing':routes,'paired_analysis':analysis,
        'routing_reloaded_control_changes':reload_changes,
        'audit':{'protected_files_unchanged':len(protected),'regression_tests_passed':int(tests.group(1)),
                 'formal_fresh_answers':400,'observations':observations}}
    write(OUT/'results_and_analysis.json',report)
    for file in ['full_report.json','routing_paired_report.json','ablation_100_report.json','exact_verify_100_report.json',
                 'paired_answer_analysis.json','answer_drift_analysis.json']:
        shutil.copy2(RUN/file,OUT/file)
    for result in full['datasets']:
        for source in [Path(result['prediction_file']),Path(result['prediction_file']).with_suffix('.serial.json')]:
            shutil.copy2(source,OUT/source.name)
    for result in routes['datasets']:
        for row in result['results']:
            source=Path(row['prediction_file']);shutil.copy2(source,OUT/source.name)
    shutil.copy2(ROOT/'work/shared_token_recovery_all_tests.log',OUT/'regression_tests.log')
    code_names=set(full['source_sha256'])|{'benchmark/diagnose_shared_token_recovery.py','benchmark/run_routing_recovery_ablation.py',
        'benchmark/analyze_exact_bridge_recovery.py','benchmark/publish_exact_bridge_recovery.py','tests/test_bridge_query_fast.py'}
    for name in code_names:
        target=OUT/'code'/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/name,target)
    for source in (RUN/'code_before').rglob('*.py'):
        target=OUT/'code'/'work/shared_token_recovery/code_before'/source.relative_to(RUN/'code_before')
        target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(source,target)
    write(OUT/'code_sha256.json',{name:sha(OUT/'code'/name) for name in sorted(code_names)})
    render(report)
    exact={r['dataset']:r for r in full['datasets'] if r['variant']=='exact'}
    token={r['dataset']:r for r in full['datasets'] if r['variant']=='token_no_route'}
    text=['# Bridge RAG：局部表示回退排查与恢复实验','',
        '两个 benchmark 各固定100题；恢复方案与 token 对照在同一轮交错调用 deepseek-v4.1-flash，正式新答案共400条。旧 baseline、旧表和现有树/摘要均保留。','',
        '## 三项修改的影响','',
        '- 全局 Query 向量：两个 benchmark 各100题，逐值一致；共享执行后端本身没有改变排序输入。',
        '- 查询局部表示：从独立窗口编码改为整段 token 池化，且排除了 CLS/SEP，属于表示变化；不能视作等价提速。',
        '- 离线指纹：所有来源关联和位置均保留，但整段文本中的局部 token 表示与独立窗口表示不同；沿用旧阈值会改变筛选。',
        '- 轻量路由：同一加载的 Cuckoo filter 上开关对照，AALCR仅3题改变Prompt，MedQA为0题。对应答案消融见报告。',
        '- 初次新旧试验中，即使18道AALCR的完整Prompt相同，答案分数仍有波动。因此当前采用同轮配对，并保留跨轮波动证据。','',
        '## 恢复方案','',
        '恢复原来的独立窗口语义指纹及对应阈值；保留预建树、源索引、缓存、编译执行和延迟精检。Query相同的局部窗口复用全局向量，其他必要窗口按2条合批。所有被选摘要仍须通过原来的实体语境门控，不允许用置信度跳过拒绝条件。','',
        '这意味着没有保留不等价的 token 池化硬过滤；恢复方案只保留已验证不改变检索结果的提速手段。','',
        '| Benchmark | 同轮 token 对照 R1 | 恢复方案 R1 | 恢复方案完整检索 ms |','|---|---:|---:|---:|']
    for d in ['aalcr','medqa']:
        text.append(f"| {d.upper()} | {token[d]['metrics']['ROUGE-1']:.4f} | {exact[d]['metrics']['ROUGE-1']:.4f} | {exact[d]['serial_mean']*1000:.2f} |")
    text+=['','检索时间包含Query编码、实体识别、检索和完整Prompt拼装，排除模型/索引加载、离线建树和API生成。',
        '“检索结果等价”不等于“每次生成分数相同”：历史 Ours 的 AALCR ROUGE-1 为0.2604、MedQA为0.3819。当前新答案必须据实对照，不能把结构恢复误称为历史指标完全恢复。',
        '本轮恢复方案相对token对照的ROUGE-1差值，AALCR为+0.0324（按题bootstrap 95%区间[-0.0214,0.0922]），MedQA为+0.0366（[-0.0088,0.0834]）。两个区间均跨0，不能据此宣称稳定的质量增益。',
        f"路由消融重新加载原生Cuckoo filter后，关闭路由时相对主配对实验有{reload_changes['aalcr']}道AALCR和{reload_changes['medqa']}道MedQA的Prompt发生变化；这些Prompt的新答案同时用于开/关两组，避免把重载差异算成路由效果。因此路由表的关闭组分数可能与主配对表略有不同。",
        '单次API答案仍有随机性；配对bootstrap按题抽样，不能消除供应商后端或重复生成的全部方差。查询/文档单侧替换仅用于结构诊断，不能当作可部署的混合表示算法。','',
        f"回归测试 {tests.group(1)} 项通过，历史文件校验通过。完整质量、时间对照、消融和限制见PDF及JSON。"]
    (OUT/'README.md').write_text('\n'.join(text)+'\n')
    with zipfile.ZipFile(OUT/'bridge_exact_recovery_results.zip','w',zipfile.ZIP_DEFLATED) as z:
        for path in sorted(OUT.rglob('*')):
            if path.is_file() and path.suffix not in ['.zip','.png']:
                z.write(path,str(path.relative_to(OUT)))
    print(json.dumps({'passed':True,'output':str(OUT),'fresh_answers':400,'tests':int(tests.group(1))}))


def render(report):
    from reportlab.lib import colors
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    from reportlab.pdfgen import canvas
    from reportlab.platypus import Paragraph,Table,TableStyle
    fonts=Path('/System/Library/Fonts/Supplemental')
    for name,file in [('Paper','Times New Roman.ttf'),('PaperBold','Times New Roman Bold.ttf')]:
        pdfmetrics.registerFont(TTFont(name,str(fonts/file)))
    pdfmetrics.registerFontFamily('Paper',normal='Paper',bold='PaperBold',italic='Paper',boldItalic='PaperBold')
    pdf=canvas.Canvas(str(OUT/'bridge_exact_recovery_report.pdf'),pagesize=(1420,680))
    pdf.setTitle('Bridge RAG: representation ablation and quality-preserving recovery')
    checks=[]
    def page(headers,body,widths,caption,note,styles=None):
        table=Table([headers]+body,colWidths=widths,rowHeights=[38]+[34]*len(body))
        table.setStyle(TableStyle([('FONTNAME',(0,0),(-1,-1),'Paper'),('FONTNAME',(0,0),(-1,0),'PaperBold'),
            ('FONTSIZE',(0,0),(-1,-1),15),('VALIGN',(0,0),(-1,-1),'MIDDLE'),('ALIGN',(2,0),(-1,-1),'CENTER'),
            ('LEFTPADDING',(0,0),(-1,-1),8),('LINEABOVE',(0,0),(-1,0),.8,colors.black),
            ('LINEBELOW',(0,0),(-1,0),.7,colors.black),('LINEBELOW',(0,-1),(-1,-1),.7,colors.black),*(styles or [])]))
        _,h=table.wrap(1300,600);table.drawOn(pdf,60,645-h)
        title=Paragraph(caption,ParagraphStyle('caption',fontName='Paper',fontSize=15,leading=20))
        _,th=title.wrap(1300,100);title.drawOn(pdf,60,645-h-17-th)
        footer=Paragraph(note,ParagraphStyle('note',fontName='Paper',fontSize=12,leading=17))
        _,nh=footer.wrap(1300,250);y=645-h-32-th-nh;assert y>20
        footer.drawOn(pdf,60,y)
        checks.append({'numeric_cells':[str(x) for row in body for x in row if re.fullmatch(r'-?\d+\.\d{2,4}',str(x))],
                       'table_bottom':35+h})
        pdf.showPage()
    fresh={(r['dataset'],r['variant']):r for r in report['protocol']['datasets']}
    baseline=read(PROJECT/'outputs/same-api-100/same_api_100_results.json')
    old={(r['dataset'],r['method']):r for r in baseline['results']}
    names={'naive':'Naive RAG','raptor':'RAPTOR','tree':'Tree RAG','graph':'Graph RAG','bridge':'Bridge RAG (Exact recovery, Ours)'}
    body=[];styles=[]
    for dataset in ['aalcr','medqa']:
        start=len(body)+1;group=[]
        for method in ['naive','raptor','tree','graph','bridge']:
            row=fresh[dataset,'exact'] if method=='bridge' else old[dataset,method]
            timing=row['serial_mean'] if method=='bridge' else row['serial_retrieval_replay']['mean']
            group.append([row['metrics'][k] for k in QUALITY]+[timing])
            body.append([dataset.upper() if method=='naive' else '',names[method],*[f'{x:.4f}' for x in group[-1]]])
        best=[(max if i<5 else min)(row[i] for row in group) for i in range(6)]
        for j,row in enumerate(group):
            for i,v in enumerate(row):
                if abs(v-best[i])<1e-12:styles.append(('FONTNAME',(i+2,start+j),(i+2,start+j),'PaperBold'))
        styles.extend([('SPAN',(0,start),(0,len(body))),('FONTNAME',(0,start),(0,len(body)),'PaperBold'),('LINEBELOW',(0,len(body)),(-1,len(body)),.7,colors.black)])
    page(['Dataset','Method',*QUALITY,'Retrieval (s)'],body,[95,335,125,125,125,105,155,235],
        '<b>Table 1.</b> Fresh recovery results on the fixed AA100 and MedQA100; all baseline cells retained.',
        'Deepseek-v4.1-flash, temperature 0, top-k 3, 8,000-token context cap. Ours is newly measured from 200 fresh answers. '
        'Baseline quality and timings are retained from the previous same-API study, not rerun. Ours full warm serial retrieval includes Query encoding, '
        'entity recognition, exact local-window gates, tree/chunk retrieval and complete Prompt assembly; loading, offline indexing and answer generation are excluded. '
        'Every source and full Prompt is checked twice before API dispatch. Retained Tree/Graph baselines are source-relation reimplementations. '
        'Cross-run baseline comparisons are descriptive.',styles)
    body=[]
    for dataset in ['aalcr','medqa']:
        historical=old[dataset,'bridge']['metrics']
        body.append([dataset.upper(),'Historical Ours (separate run)',*[f'{historical[k]:.4f}' for k in QUALITY],'-'])
        for variant,label in [('token_no_route','Token pooling, routing off'),('exact','Exact recovery')]:
            row=fresh[dataset,variant]
            body.append(['',label,
                *[f"{row['metrics'][k]:.4f}" for k in QUALITY],f"{row['serial_mean']*1000:.2f}"])
    page(['Dataset','Same-round method',*QUALITY,'Retrieval (ms)'],body,[95,335,125,125,125,105,155,235],
        '<b>Table 2.</b> Current-round paired generation: each algorithm answers the same 100 questions per dataset.',
        'All 400 current-round answers are fresh. Historical Ours metrics are shown as a separate-run reference only; they are not reused for either current algorithm. '
        'The two current algorithms share one loaded native Cuckoo filter per dataset. '
        'Request order alternates by question and both arms run in one eight-worker API executor, after serial retrieval preparation is complete. '
        'This limits cross-run confounding but each algorithm/question still has only one answer draw. '
        'Recovery uses the original isolated-window representation, compiled inference, Query-identical reuse and batches of two needed local windows. '
        'It does not use pooled-token fingerprints as a hard rejection gate.')
    body=[]
    for row in report['ablation']['datasets']:
        d=row['dataset'];v=row['variants'];n=row['samples']
        body.extend([[d.upper(),'Global vector backend only',str(n-v['global_only']['same_prompt_as_legacy']),'0.0000','Exact vectors'],
            ['', 'Query-local pooling only (diagnostic)',str(n-v['query_only_DIAGNOSTIC']['same_prompt_as_legacy']),'-','Old document gates'],
            ['', 'Document pooling only (diagnostic)',str(n-v['document_only_DIAGNOSTIC']['same_prompt_as_legacy']),'-','Old Query gates'],
            ['', 'Both pooled; routing off',str(n-v['matched_no_routing']['same_prompt_as_legacy']),'-','Matched new policy'],
            ['', 'Routing on vs off',str(row['routing_changed_prompts']),'-','Same loaded filter']])
    page(['Dataset','Structural ablation','Changed Prompts / 100','Max vector difference','Interpretation'],body,[95,370,270,270,295],
        '<b>Table 3.</b> Factor-by-factor retrieval changes before recovery; references and answers are not used.',
        'The two one-sided pooling variants deliberately mix representations only to diagnose which replacement changes selection; they are not deployable algorithms '
        'and are not assigned answer-quality results. The effects interact and must not be added. Full Query vectors are exactly equal in both datasets. '
        'The versioned token index preserves every entity/source/span/importance record, but its representations change: full-text contextual tokens differ from '
        'encoding the isolated local window, and pooling excludes special tokens. Keeping the old Hamming threshold therefore changes gate decisions. '
        'Confidence routing affects only three AALCR Prompts and no MedQA Prompts; it cannot explain the bulk of retrieval drift.')
    body=[]
    for row in report['timing_verification']['datasets']:
        for mode,label in [('legacy','Original fast1 control'),('compiled_2','Exact recovery, batch 2')]:
            m=row['modes'][mode]
            body.append([row['dataset'].upper() if mode=='legacy' else '',label,f"{m['mean']*1000:.2f}",f"{m['p95']*1000:.2f}",
                f"{m['mean_context_encoder_calls']:.2f}",str(row['same_prompt_and_sources_all_modes'])+'/100'])
    page(['Dataset','Same-filter timing control','Mean (ms)','p95 (ms)','Local calls','Prompt checks'],body,[95,370,220,220,150,245],
        '<b>Table 4.</b> Alternating serial timing controls, with Query-identical reuse and exact local-window gates.',
        'Timing controls use the actual saved pre-recovery selector, CPU/BLAS one thread, the same loaded forest/filter, and rotated method order; '
        'all four execution modes have identical full Prompts and sources on all 200 queries. These timing replays are separate from Table 1/2 serial preparation. '
        'Recovered exact semantics preserve only part of the token variant speed gain; the independent-window computation has not disappeared.')
    body=[]
    for row in report['routing']['datasets']:
        for result in row['results']:
            body.append([row['dataset'].upper() if result['mode']=='off' else '', 'Confidence routing '+result['mode'],
                *[f"{result['metrics'][k]:.4f}" for k in QUALITY]])
    intervals=[]
    for row in report['paired_analysis']['datasets']:
        lo,hi=row['question_paired_bootstrap_r1_95ci']
        intervals.append(f"{row['dataset'].upper()}: recovery minus token-control ROUGE-1 {row['recovery_minus_token_no_route_r1']:+.4f}, "
                         f"question-bootstrap 95% CI [{lo:+.4f}, {hi:+.4f}].")
    page(['Dataset','Same-filter routing test',*QUALITY],body,[95,330,175,175,175,175,175],
        '<b>Table 5.</b> Confidence-routing answer ablation and uncertainty of the current-round recovery comparison.',
        'For route on/off, identical complete Prompts share one measured answer, so response randomness cannot create a fake routing effect. '
        'Both arms share the loaded index/filter. AALCR routing changes three Prompts; MedQA routing changes none. '
        f"This separate native-filter reload changes {report['routing_reloaded_control_changes']['aalcr']} AALCR and {report['routing_reloaded_control_changes']['medqa']} MedQA no-route Prompts relative to Table 2; "
        'those answers are refreshed for BOTH arms, so off-arm scores can differ from Table 2. '
        +' '.join(intervals)+' Bootstrap resamples the 100 questions (10,000 replicates, seed 42); it does not estimate all repeated-generation or backend variance. '
        'Both intervals contain zero: this experiment does not establish a stable answer-quality improvement. '
        'These are exploratory results on the same fixed benchmark questions, not a separately held-out validation set. '
        'The original pooled-token variant remains an independent experiment; no historical baseline or result file is replaced.')
    pdf.save()
    import pdfplumber
    with pdfplumber.open(OUT/'bridge_exact_recovery_report.pdf') as document:
        assert len(document.pages)==len(checks)==5
        for p,check in zip(document.pages,checks):
            text=p.crop((60,35,1360,check['table_bottom'])).extract_text()
            numbers=re.findall(r'(?<![\d.])-?\d+\.\d{2,4}(?![\d.])',text)
            assert numbers==check['numeric_cells'],(p.page_number,numbers,check['numeric_cells'])
            assert all(c['x0']>=0 and c['x1']<=1420.1 and c['top']>=0 and c['bottom']<=680.1 for c in p.chars)
    write(OUT/'pdf_verification.json',{'passed':True,'pages':5,'numeric_tables_match':True,'all_characters_in_page':True})


if __name__=='__main__':main()
