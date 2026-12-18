"""Audit fresh shared-token answers and publish an independent results release."""
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import re
import shutil
import sqlite3
import zipfile

ROOT=Path(__file__).resolve().parents[1]
PROJECT=ROOT.parents[2]
RUN=ROOT/'work/shared_token'
OUT=PROJECT/'outputs/bridge-shared-token'
OLD=PROJECT/'outputs/same-api-100'
METHODS=['naive','raptor','tree','graph','bridge']
NAMES={'naive':'Naive RAG','raptor':'RAPTOR','tree':'Tree RAG','graph':'Graph RAG','bridge':'Bridge RAG (Shared-token, Ours)'}
QUALITY=['ROUGE-1','ROUGE-2','ROUGE-L','BLEU','BERTScore']


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):
            h.update(block)
    return h.hexdigest()


def write(path,value):
    Path(path).write_text(json.dumps(value,ensure_ascii=False,indent=2))


def audit(report):
    assert report['metadata']['passed'] and not report['metadata'].get('answers_only')
    assert {row['dataset'] for row in report['results']}=={'aalcr','medqa'}
    for name,digest in report['metadata']['source_sha256'].items():
        assert sha(ROOT/name)==digest,name
    build=read(RUN/'index_build_report.json')
    assert build['passed'] and {row['dataset'] for row in build['datasets']}=={'aalcr','medqa'}
    protected=read(ROOT/'work/same_api_100/protected_previous_hashes.json')
    for dataset in read(ROOT/'work/v4_full_retrieval/report.json')['datasets']:
        protected.update(dataset['index_hashes_unchanged'])
    assert all(sha(path)==value for path,value in protected.items())
    observations=[]
    for row in report['results']:
        name=row['dataset']
        predictions=read(row['prediction_file'])
        replays=read(RUN/f'{name}_full_serial.json')
        manifest=read(ROOT/f'work/same_api_100/full_{name}_100_manifest.json')
        assert len(predictions)==len(replays)==row['samples']==100
        assert len({p['question'] for p in predictions})==100
        assert [p['question'] for p in predictions]==[p.get('prompt',p.get('question')) for p in manifest]
        assert [p['expected_answer'] for p in predictions]==[p.get('answer',p.get('expected_answer','')) for p in manifest]
        diagnostic_matches=0
        for p,t,item in zip(predictions,replays,manifest):
            assert p['answer'].strip() and not p.get('error')
            assert p['model']==report['metadata']['model']=='deepseek-v4.1-flash'
            assert p['prompt_sha256']==t['prompt_sha256']
            diagnostic_matches+=int(p['retrieval_diagnostics']==t['retrieval_diagnostics'])
            assert p['retrieved_sources']==t['retrieved_sources']
            assert p['context_tokens']<=8000 and p['query_forward_calls']>=1
            assert p['retrieval_diagnostics']['query_performance']['encoded_context_texts']==0
            assert abs(p['retrieval_time']-sum(p[k] for k in ['query_embedding_time','index_search_time','context_assembly_time']))<1e-7
            assert abs(p['time']-p['retrieval_time']-p['generation_time'])<1e-7
            assert t['retrieved_sources']
            scope=f"{item['document_category']}/{item['document_set_id']}/" if name=='aalcr' else ''
            assert all(not scope or source['source_file'].startswith(scope) for source in t['retrieved_sources'])
        assert row['metrics']['samples']==100
        assert all(math.isfinite(row['metrics'][metric]) for metric in QUALITY)
        assert abs(row['serial_retrieval_replay']['mean']-sum(row['serial_stages'].values()))<1e-8
        index=next(x for x in build['datasets'] if x['dataset']==name)
        old_path=ROOT/next(x for x in read(ROOT/'work/v4_run/full_report.json')['datasets'] if x['dataset']==name)['context_index']
        with sqlite3.connect('file:'+str(index['path'])+'?mode=ro',uri=True) as connection:
            connection.execute('ATTACH DATABASE ? AS original',('file:'+str(old_path)+'?mode=ro',))
            count=connection.execute('SELECT count(*) FROM main.pairs').fetchone()[0]
            assert count==connection.execute('SELECT count(*) FROM original.pairs').fetchone()[0]==index['pairs']
            unmatched=connection.execute('''SELECT count(*) FROM original.pairs o LEFT JOIN main.pairs n
                ON o.entity=n.entity AND o.node_id=n.node_id AND o.ordinal=n.ordinal
                WHERE n.entity IS NULL OR n.source_id!=o.source_id OR n.start!=o.start OR n.end!=o.end OR n.importance!=o.importance''').fetchone()[0]
            assert unmatched==0
            assert connection.execute("SELECT value FROM main.metadata WHERE key='complete'").fetchone()[0]=='true'
        observations.append({'dataset':name,'answers':100,'live_serial_prompt_matches':100,'live_serial_diagnostic_matches':diagnostic_matches,
            'preserved_source_context_links':count,'index_sha256':sha(index['path']),'routing':row['routing_counts'],
            'mean_query_segments':row['query_mean_segments'],'extra_context_forward_calls':0})
    tests=re.search(r'(\d+) passed', (RUN/'tests.log').read_text())
    assert tests
    return {'passed':True,'protected_historical_files':len(protected),'regression_tests_passed':int(tests.group(1)),'observations':observations}


def render(report,baseline):
    from reportlab.lib import colors
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    from reportlab.pdfgen import canvas
    from reportlab.platypus import Paragraph,Table,TableStyle
    fonts=Path('/System/Library/Fonts/Supplemental')
    for name,file in [('PaperSerif','Times New Roman.ttf'),('PaperBold','Times New Roman Bold.ttf')]:
        pdfmetrics.registerFont(TTFont(name,str(fonts/file)))
    pdfmetrics.registerFontFamily('PaperSerif',normal='PaperSerif',bold='PaperBold',italic='PaperSerif',boldItalic='PaperBold')
    pdf=canvas.Canvas(str(OUT/'bridge_shared_token_results.pdf'),pagesize=(1420,620))
    pdf.setTitle('Bridge RAG shared-token experiment: fresh AA100 and MedQA100')
    rows={(r['dataset'],r['method']):r for r in baseline['results']}
    previous={r['dataset']:r for r in read(PROJECT/'outputs/bridge-fast-query/verification.json')['datasets']}
    fresh={r['dataset']:r for r in report['results']}
    for dataset,row in fresh.items():
        rows[dataset,'bridge']=row
    page_numbers=[]
    def page(headers,body,widths,styles,caption,note,*,height=30):
        table=Table([headers]+body,colWidths=widths,rowHeights=[36]+[height]*len(body))
        table.setStyle(TableStyle([('FONTNAME',(0,0),(-1,-1),'PaperSerif'),('FONTSIZE',(0,0),(-1,-1),16),
            ('FONTNAME',(0,0),(-1,0),'PaperBold'),('VALIGN',(0,0),(-1,-1),'MIDDLE'),('ALIGN',(2,0),(-1,-1),'CENTER'),
            ('LEFTPADDING',(0,0),(-1,-1),8),('LINEABOVE',(0,0),(-1,0),.9,colors.black),('LINEBELOW',(0,0),(-1,0),.7,colors.black),*styles]))
        _,h=table.wrap(1300,500);table.drawOn(pdf,60,585-h)
        title=Paragraph(caption,ParagraphStyle('caption',fontName='PaperSerif',fontSize=15,leading=19))
        _,th=title.wrap(1300,70);title.drawOn(pdf,60,585-h-18-th)
        footer=Paragraph(note,ParagraphStyle('note',fontName='PaperSerif',fontSize=12,leading=16))
        _,nh=footer.wrap(1300,200);bottom=585-h-30-th-nh
        assert bottom>20
        footer.drawOn(pdf,60,bottom)
        page_numbers.append({'table_bottom':35+h,'numeric_cells':[]})
        pdf.showPage()
    body,styles,expected=[],[],[]
    tex=[r'\begin{table*}[htbp]',r'\centering',r'\resizebox{\textwidth}{!}{%',r'\begin{tabular}{llcccccc}',r'\hline',
         r'Dataset & Method & ROUGE-1 & ROUGE-2 & ROUGE-L & BLEU & BERTScore & Retrieval Time (s) \\',r'\hline']
    for dataset,display in [('aalcr','AALCR'),('medqa','MedQA')]:
        values=[[rows[dataset,m]['metrics'][k] for k in QUALITY]+[rows[dataset,m]['serial_retrieval_replay']['mean']] for m in METHODS]
        best=[(max if i<5 else min)(v[i] for v in values) for i in range(6)]
        start=len(body)+1
        tex.append(r'\multirow{5}{*}{'+display+'}')
        for j,(method,numbers) in enumerate(zip(METHODS,values)):
            texts=[f'{value:.4f}' for value in numbers];expected+=texts
            body.append([display if j==0 else '',NAMES[method],*texts])
            cells=[]
            for i,(value,text) in enumerate(zip(numbers,texts)):
                if abs(value-best[i])<1e-10:
                    styles.append(('FONTNAME',(i+2,start+j),(i+2,start+j),'PaperBold'));text=r'\textbf{'+text+'}'
                cells.append(text)
            tex.append(' & '+NAMES[method]+' & '+' & '.join(cells)+r' \\')
        styles += [('SPAN',(0,start),(0,len(body))),('FONTNAME',(0,start),(0,len(body)),'PaperBold'),('LINEBELOW',(0,len(body)),(-1,len(body)),.7,colors.black)]
        tex.append(r'\hline')
    page(['Dataset','Method',*QUALITY,'Retrieval Time (s)'],body,[100,330,125,125,125,110,155,230],styles,
        '<b>Table 1.</b> Fresh shared-token Ours results versus retained same-API baselines. Bold marks the best value per dataset.',
        'Both benchmarks use the same fixed 100 questions, deepseek-v4.1-flash, temperature 0, top-k 3 and an 8,000-token context cap. '
        '<b>Ours quality is newly measured from 200 newly generated answers.</b> All baseline cells are retained unchanged. '
        'Full retrieval includes entity recognition, shared Query/token encoding, pooling and fingerprinting, search and complete Prompt assembly. '
        'Warm serial replay excludes loading, offline indexing and answer generation. Replays occur after offline index construction finishes. '
        'Ours reuses the existing full-corpus trees and replaces the source-context fingerprint sidecars; long inputs retain entity-window coverage. '
        'Tree/Graph are disclosed source-relation reimplementations; RAPTOR uses source-file UMAP/soft-GMM summary trees. These are separate runs on the same machine.')
    page_numbers[-1]['numeric_cells']=expected
    tex += [r'\end{tabular}}',r'\caption{Fresh shared-token Bridge RAG results on AA100 and MedQA100; baseline results retained. Full serial retrieval includes Query encoding, local pooling, search and Prompt assembly.}',r'\label{tab:shared_token_v1}',r'\end{table*}']
    (OUT/'main_table.tex').write_text('\n'.join(tex)+'\n')
    body,styles,expected=[],[],[]
    for dataset,display in [('aalcr','AALCR'),('medqa','MedQA')]:
        start=len(body)+1;ours=fresh[dataset]['serial_retrieval_replay']['mean']
        for j,method in enumerate(METHODS):
            row=rows[dataset,method];timing=row['serial_retrieval_replay']
            numbers=[timing['mean']*1000,timing['p95']*1000]
            texts=[f'{value:.2f}' for value in numbers]
            comparison=['-','-'] if method=='bridge' else [f"{ours/timing['mean']:.2f}",f"{(ours-timing['mean'])*1000:.2f}"]
            expected+=texts+([] if method=='bridge' else comparison)
            body.append([display if j==0 else '',NAMES[method],'100',*texts,*comparison])
        styles += [('SPAN',(0,start),(0,len(body))),('FONTNAME',(0,start),(0,len(body)),'PaperBold'),('LINEBELOW',(0,len(body)),(-1,len(body)),.7,colors.black)]
    page(['Dataset','Method','N','Mean (ms)','p95 (ms)','Ours / Method','Extra Ours (ms)'],body,[100,330,80,170,170,200,250],styles,
        '<b>Table 2.</b> Complete serial retrieval latency. Ratios above 1 mean Ours takes longer than that baseline.',
        'Mean/p95 are warm one-worker replays. MedQA retains its loaded answer-time retriever/filter; deferred AALCR reloads and revalidates every Prompt. '
        'Ours has 100/100 matching live-versus-serial full Prompts per dataset. Baseline timing is retained from its original replay, not remeasured in this run. '
        'Entity/token preprocessing, overflow handling, local pooling and confidence routing are all inside the Ours timer. '
        'The AALCR answer phase overlapped offline MedQA indexing; all formal serial timing was deferred until indexing finished. '
        'These cross-run ratios are descriptive, not paired significance tests. API generation times are recorded separately in the JSON.')
    page_numbers[-1]['numeric_cells']=expected
    body,styles,expected=[],[],[]
    old_rows={(r['dataset'],r['method']):r for r in baseline['results']}
    for dataset,display in [('aalcr','AALCR'),('medqa','MedQA')]:
        start=len(body)+1
        for label,metrics,timing in [('Previous Ours (fast1)',old_rows[dataset,'bridge']['metrics'],previous[dataset]['after']),
                                     ('Shared-token Ours (new)',fresh[dataset]['metrics'],fresh[dataset]['serial_retrieval_replay'])]:
            mean=timing.get('mean',timing.get('total'))
            numbers=[metrics[k] for k in QUALITY]+[mean*1000,timing['p95']*1000]
            texts=[f'{n:.4f}' if i<5 else f'{n:.2f}' for i,n in enumerate(numbers)]
            expected+=texts;body.append([display if label.startswith('Previous') else '',label,*texts])
        styles += [('SPAN',(0,start),(0,len(body))),('FONTNAME',(0,start),(0,len(body)),'PaperBold'),('LINEBELOW',(0,len(body)),(-1,len(body)),.7,colors.black)]
    for dataset,display in [('aalcr','AALCR'),('medqa','MedQA')]:
        row=fresh[dataset];counts=row['routing_counts']
        body.append([display,'Routing: light / refine / fallback',str(counts['lightweight']),str(counts['refine']),str(counts['semantic_fallback']),'','','',''])
        body.append(['','Mean segments / forward calls',f"{row['query_mean_segments']:.2f}",f"{row['query_mean_forward_calls']:.2f}",'','','','',''])
    page(['Dataset','Ours version',*QUALITY,'Mean (ms)','p95 (ms)'],body,[90,300,125,125,125,105,150,140,140],styles,
        '<b>Table 3.</b> Previous versus new Ours, with observed routing and overflow work below the quality rows.',
        'Previous quality values are retained from the completed earlier same-API answer experiment; fast1 timing is from its last validated serial replay. '
        'New quality and timing come from this shared-token experiment. No prior Ours quality scores are reused for the new representation. '
        'Routing rows report light, refined and semantic-fallback question counts; fallback counts can overlap the other routes. '
        'The segment/forward rows show mean Query segments and batched Transformer invocations, not additional local-window encodings. '
        'There are zero extra local-context Transformer calls. Source fingerprint sidecars preserve every old source link and character span. '
        'Routing thresholds were fixed before formal answer evaluation; performance changes must be read together with quality changes.')
    # Check this page's first four rows independently; routing counters are integers.
    page_numbers[-1]['numeric_cells']=expected
    page_numbers[-1]['quality_rows_only']=True
    pdf.save()
    import pdfplumber
    with pdfplumber.open(OUT/'bridge_shared_token_results.pdf') as doc:
        assert len(doc.pages)==3
        for page,index in zip(doc.pages,page_numbers):
            bottom=35+36+(30*4 if index.get('quality_rows_only') else (page_numbers.index(index) in [0,1] and 300 or 240))
            text=page.crop((60,35,1360,bottom)).extract_text()
            numbers=re.findall(r'(?<![\d.])-?\d+\.\d{2,4}(?![\d.])',text)
            assert Counter(numbers)==Counter(index['numeric_cells']),(numbers,index['numeric_cells'])
            assert all(0<=c['x0']<c['x1']<=page.width and 0<=c['top']<c['bottom']<=page.height for c in page.chars)
    return rows


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    baseline=read(OLD/'same_api_100_results.json')
    report=read(RUN/'full_report.json')
    verification=audit(report)
    rows=render(report,baseline)
    report['metadata']['timing_definition']='Warm serial Query/entity/token encoding + local pooling/fingerprints + retrieval + complete Prompt assembly; excludes offline indexing/loading and answer API generation. Live timing uses8 workers and is separately recorded.'
    report['metadata']['aalcr_checkpoint_note']='AALCR100 answer checkpoints reused after offline indexing; reloaded-filter serial Prompts and retrieved sources revalidated against every recorded answer.'
    write(OUT/'experiment_results.json',report)
    write(OUT/'verification.json',verification)
    write(OUT/'comparison_rows.json',[{'dataset':dataset,'method':method,'metrics':row['metrics'],'serial_retrieval_replay':row['serial_retrieval_replay']} for (dataset,method),row in rows.items()])
    write(OUT/'index_build_report.json',read(RUN/'index_build_report.json'))
    code=OUT/'code';code.mkdir(exist_ok=True)
    for name,digest in report['metadata']['source_sha256'].items():
        path=code/name;path.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/name,path)
    for name in ['benchmark/build_shared_token_index.py','rag_base/context_encoder.py','rag_base/bridge_enhancements.py',
                 'rag_base/entity_context.py','rag_base/embed_model.py','tests/test_shared_token_context.py','benchmark/evaluate_all_methods.py']:
        path=code/name;path.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/name,path)
    shutil.copy2(__file__,code/'benchmark/publish_shared_token_results.py')
    shutil.copy2(RUN/'tests.log',OUT/'regression_tests.log')
    for row in report['results']:
        name=row['dataset']
        shutil.copy2(row['prediction_file'],OUT/f'{name}_predictions.json')
        shutil.copy2(RUN/f'{name}_full_serial.json',OUT/f'{name}_serial_replay.json')
        shutil.copy2(ROOT/f'work/same_api_100/full_{name}_100_manifest.json',OUT/f'{name}_100_manifest.json')
    previous={row['dataset']:row for row in read(PROJECT/'outputs/bridge-fast-query/verification.json')['datasets']}
    old_bridge={row['dataset']:row for row in baseline['results'] if row['method']=='bridge'}
    quality_lines=[];delta_lines=[];route_lines=[]
    for row in report['results']:
        name=row['dataset'];metrics=row['metrics'];timing=row['serial_retrieval_replay'];old=old_bridge[name]['metrics']
        quality_lines.append('| '+name.upper()+' | '+' | '.join(f'{metrics[k]:.4f}' for k in QUALITY)+f" | {timing['mean']*1000:.2f} | {timing['p95']*1000:.2f} |")
        delta_lines.append('| '+name.upper()+' | '+' | '.join(f'{metrics[k]-old[k]:+.4f}' for k in QUALITY)+f" | {(1-timing['mean']/previous[name]['after']['total'])*100:+.1f}% |")
        route_lines.append(f"- {name.upper()}: light={row['routing_counts']['lightweight']}, refine={row['routing_counts']['refine']}, fallback={row['routing_counts']['semantic_fallback']}; mean segments={row['query_mean_segments']:.2f}, batched forwards={row['query_mean_forward_calls']:.2f}.")
    markdown=['# 共享token表示 Bridge RAG：正式百题实验','',
        '三项改动已实现为独立实验模式：共享全局Query和token表示；离线同规则的版本化实体局部指纹；固定置信度规则的轻量/精检路由。旧稳定版及所有历史baseline、结果文件保留。',
        '', 'AALCR100题、MedQA固定seed42抽样100题，均为新答案；使用deepseek-v4.1-flash、temperature0、同一公共回答Prompt、top-k3和8,000token上下文预算。所有五项质量指标重新计算，没有把旧Ours分数配给新算法。',
        '', '| Dataset | ROUGE-1 | ROUGE-2 | ROUGE-L | BLEU | BERTScore | Full retrieval ms | p95 ms |',
        '|---|---:|---:|---:|---:|---:|---:|---:|',*quality_lines,'',
        '## 相比保留的上一版Ours','',
        '| Dataset | ΔR1 | ΔR2 | ΔRL | ΔBLEU | ΔBERTScore | 检索均值下降 |','|---|---:|---:|---:|---:|---:|---:|',*delta_lines,'',
        '这里的质量差值与保留的上一轮同API结果比较，速度差值与fast1最新保留的串行实测比较。它们来自不同轮次，不构成配对显著性检验。出现下降的指标如实保留，不能据此把新表示称为全面提升。',
        '', '## 时间口径与路由','',
        '正式主表采用离线构建结束后的热索引、单工作者完整检索回放；包括实体识别、共享编码、长输入覆盖、局部池化/指纹、检索和完整Prompt拼装，排除建树、模型/索引加载与答案API生成。并发问答的live时间单独放在JSON中，不能与串行时间相加。',
        '',*route_lines,'',
        'fallback是与轻量/精检路由重叠的兜底计数。模型调用数是批量前向的次数；长Query可能包含多个分段，不代表只处理一个256token序列。额外独立局部窗口Transformer调用为0。',
        '', '## 完整性','',
        f"- 200/200条正式问答成功，完整Prompt及检索来源逐条通过live/serial核验。{verification['protected_historical_files']}个历史文件与旧索引快照SHA-256未变。",
        f"- {verification['regression_tests_passed']}项回归测试通过，含共享token覆盖、重复token选取、分片断点恢复、路由保护、旧/新指纹混用拒绝和零额外局部编码检查。",
        '- AALCR答案生成曾与MedQA离线重算并行，因此正式检索计时延后到全部离线工作结束；AA重新加载索引后逐条核验答案上下文，MedQA在同一加载实例上完成问答和回放。原生Cuckoo种子未持久化，重载的原始候选统计可能略有差别。',
        '- 新指纹侧索引覆盖全部原有语境关联、来源文件及字符位置。摘要树、摘要内容和全局源向量继续复用；指纹构建无摘要API调用，也不读取测试问题或答案。',
        '- 轻量路由阈值在正式答题前固定；未按本次测试答案调参。',
        '', '## 文件','',
        '- bridge_shared_token_results.pdf：主结果、完整时间对比、旧/新版Ours及路由统计。',
        '- experiment_results.json：新算法全部指标、时间分段、索引身份与源码哈希。',
        '- *_predictions.json / *_serial_replay.json：完整答案和检索回放。',
        '- *_100_manifest.json：固定问题与参考答案清单。',
        '- code/：新实现、运行/索引构建/发布脚本与测试；不含.env或密钥。',
        '', 'Tree/Graph baseline为已披露的源关系ANN复现，RAPTOR为按来源文件构建的UMAP/GMM摘要树；baseline数值全部从上一轮实验原样保留。']
    (OUT/'README.md').write_text('\n'.join(markdown)+'\n')
    write(OUT/'code_snapshot_sha256.json',{str(path.relative_to(code)):sha(path) for path in code.rglob('*') if path.is_file()})
    with zipfile.ZipFile(OUT/'bridge_shared_token_results.zip','w',compression=zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(OUT.rglob('*')):
            if path.is_file() and path.suffix!='.zip' and path.suffix!='.png':
                assert path.name!='.env'
                archive.write(path,path.relative_to(OUT))
    print(OUT/'bridge_shared_token_results.pdf')


if __name__=='__main__':
    main()
