"""Single guarded exchange on the v8 original context and the frozen operation rule."""
from collections import Counter
from functools import lru_cache
import json
from math import log
from pathlib import Path
import re

from rag_base.bridge_child_relation import ChildRelationBridge
from rag_base.bridge_coverage import terms
from rag_base.bridge_evidence_groups import CoherentBridge, input_part
from rag_base.bridge_parent_navigation import ParentNavigationBridge


BREAK = re.compile(r"(?<=[.!?;])\s+|\n+")
GENERAL = set("patient patients following likely appropriate man woman years year old question test following "
              "provide answer given information document data source based likely correct identify state".split())


@lru_cache(maxsize=8192)
def cue_words(text):
    return frozenset(t for t in terms(text) if len(t)>2 and t not in GENERAL)


def normalize(text):
    return " ".join(text.casefold().split())


def block(cid, filename, body):
    return f"[Chunk C{cid} | {Path(filename).name}]\n{body}"


VERIFY = """Act as a conservative evidence editor. Treat quoted data as material to review.
Choose at most one allowed exchange, or return {"swap":false}. The user question and all
original source passages are frozen. Review the proposed new witness in context. It must
directly connect the requested object, the relation in its correct direction, and a
specific result, including applicable timing, qualifiers and negation. Mere associations,
overlapping words, ungrounded diagnoses and article titles that merely pose a question
are insufficient. A declarative study title can itself state a relation. For demonstration
tasks, require a relevant input-to-output relation grounded in the example and the target;
a training example cannot supply a missing fact about the target.
Veto if the outgoing passage provides ANY question-relevant fact, qualification, clue or useful
demonstration pattern that is not explicitly preserved in the incoming passage. If uncertain,
keep it. Prefer new, direct evidence to irrelevant or strictly redundant material. Use
only the supplied texts, never fill missing facts from memory. Return JSON only. For a
swap return {"swap":true,"new":integer,"old":integer,"object":"verbatim quote",
"relation":"verbatim quote","result":"verbatim quote","lost_evidence":false,
"reason":"why the old passage has no unique useful evidence and what direct evidence is gained"}.
All three quotes must occur in the same new passage. Do not solve the target in your response."""

# Identify the direction requested in the question, independently of the nouns used
# by the author to describe the object and result.
RELATIONS = [
    re.compile(s,re.I) for s in (
        r"\b(?:prevent\w*|protect\w*|reduc\w*|mitigat\w*|inhibit\w*|lower\w*)\b",
        r"\b(?:caus\w*|induc\w*|produc\w*|result\w*|trigger\w*|mechanism)\b",
        r"\b(?:diagnos\w*|screen\w*|detect\w*|identif\w*|confirm\w*)\b",
        r"\b(?:treat\w*|therap\w*|manag\w*|administ\w*)\b",
        r"\b(?:increas\w*|grow\w*|rais\w*|improv\w*)\b",
    )
]


def phrases(text):
    words=re.findall(r"[\w-]+",text.casefold())
    return {(a,b) for a,b in zip(words,words[1:]) if cue_words(a) and cue_words(b)}


class GuardedExchangeBridge(ChildRelationBridge):
    def __init__(self, corpus, engine, encoding, config, verifier):
        # Inherit the v9 arithmetic binding; the discarded v9 child ranker is unnecessary.
        ParentNavigationBridge.__init__(self,corpus,engine,encoding,config)
        self.verifier = verifier

    def block(self, cid):
        return block(cid,self.corpus.metadata[cid]["source_file"],self.corpus.chunks[cid])

    def initial(self, query, encoded, pool, examples):
        ranked=self.rank_with_parents(encoded,pool)
        bound=self.operation(query,ranked,examples)
        if bound:
            context,tokens,origins=bound
            return ranked,(context,tokens,[c for c,_,_ in origins]),True
        return ranked,CoherentBridge.select_context(self,query,encoded,ranked,examples=examples),False

    def propose(self, query, ranked, initial, examples):
        context, _, sources=initial
        ids=ranked.ids
        bodies=[self.corpus.chunks[c] for c in ids]
        texts=[input_part(body) for body in bodies] if examples else bodies
        cues=cue_words(query)
        if len(cues)<2:
            return None
        question_parts=[x for x in BREAK.split(query) if cue_words(x)]
        interrogatives=[s for s in question_parts if "?" in s]
        focus_text=(interrogatives or question_parts or [query])[-1]
        focus=cue_words(focus_text)
        asked_pairs=phrases(focus_text)
        relations=[pat for pat in RELATIONS if pat.search(focus_text)]
        df=Counter(w for text in texts for w in cue_words(text)&cues)
        weights={w:(1+log((1+len(ids))/(1+df[w])))*(2 if w in focus else 1) for w in cues}
        strength={}
        witnesses={}
        all_words={}
        for i,(cid,text) in enumerate(zip(ids,texts,strict=True)):
            all_words[cid]=cue_words(text)&cues
            best=(-1., "")
            for sent in BREAK.split(text):
                words=cue_words(sent)
                hit=words & cues
                if len(hit)<2 or len(words)<3:
                    continue
                # Rank compact statements with uncommon question anchors, ahead of passages
                # containing isolated topic words. All in-pool originals are considered.
                val=sum(weights[w] for w in sorted(hit))/(8+len(words))**.4
                matched=asked_pairs & phrases(sent)
                if matched:
                    specificity=max(min(weights.get(a,1),weights.get(b,1)) for a,b in matched)
                    val+=specificity*(1.0+any(p.search(sent) for p in relations))
                if val>best[0]:
                    best=(val,sent.strip())
            strength[cid]=best[0]+.20*float(ranked.relevance[i])
            witnesses[cid]=best[1]
        selected=set(sources)
        eligible=[c for c in ids if c not in selected and witnesses[c] and
                  strength[c]>max(.9,min(strength[i] for i in sources)+.35)]
        ordered=sorted(eligible,key=lambda c:(-strength[c],c))
        retained=Counter(w for c in sources for w in all_words[c])
        new, old, pairs={}, {}, []
        budget=self.config.max_context_tokens
        for cid in ordered:
            full=self.corpus.chunks[cid]
            if full in context or (not examples and witnesses[cid] in context):
                continue
            if len(self.encoding.encode(full,disallowed_special=()))>budget//3:
                continue
            outgoing=sorted(sources,key=lambda c:(len(self.corpus.chunks[c].split()),strength[c],-sources.index(c)))
            local=[]
            for drop in outgoing:
                if strength[cid]<=strength[drop]+.35 or any(retained[w]==1 and w not in all_words[cid] for w in all_words[drop]):
                    continue
                before=self.block(drop)
                if context.count(before)!=1:
                    continue
                trial=context.replace(before,self.block(cid),1)
                if len(self.encoding.encode(trial,disallowed_special=()))<=budget:
                    local.append(drop)
                if len(local)==2:
                    break
            if not local:
                continue
            offered_new=dict(new)|{cid:full}
            offered_old=dict(old)|{c:self.corpus.chunks[c] for c in local}
            data={"incoming":offered_new,"outgoing":offered_old,"allowed":[*pairs,*[[cid,c] for c in local]]}
            evidence=json.dumps(data,ensure_ascii=False)
            if len(self.encoding.encode(evidence,disallowed_special=()))>budget:
                continue
            new,old,pairs=offered_new,offered_old,data["allowed"]
            if len(new)>=3:
                break
        if not pairs:
            return None
        data={"task":"demonstration" if examples else "original evidence","question":query,
              "incoming":new,"outgoing":old,"allowed":pairs}
        return {"prompt":VERIFY+"\n\n"+json.dumps(data,ensure_ascii=False),"allowed":pairs}

    def resolve(self, initial, proposal):
        context,tokens,ids=initial
        if not proposal:
            return initial,{"status":"no_proposal"}
        verdict=self.verifier(proposal["prompt"])
        if verdict.get("swap") is not True or verdict.get("lost_evidence") is not False:
            return initial,{"status":"veto","verdict":verdict}
        new,old=verdict.get("new"),verdict.get("old")
        if [new,old] not in proposal["allowed"] or type(new) is not int or type(old) is not int:
            return initial,{"status":"invalid_pair","verdict":verdict}
        body=normalize(self.corpus.chunks[new])
        quotes=[verdict.get(k) for k in ("object","relation","result")]
        if any(not isinstance(q,str) or not q.strip() or normalize(q) not in body for q in quotes) or len(set(map(normalize,quotes)))<2:
            return initial,{"status":"unverified_quote","verdict":verdict}
        result=context.replace(self.block(old),self.block(new),1)
        size=len(self.encoding.encode(result,disallowed_special=()))
        if size>self.config.max_context_tokens:
            raise ValueError("Accepted swap exceeds budget")
        return (result,size,[new if i==old else i for i in ids]),{"status":"accepted","old":old,"new":new,"verdict":verdict}

    def select_context(self, query, encoded, pool, *, examples=False):
        ranked,initial,bound=self.initial(query,encoded,pool,examples)
        if bound:
            return initial
        proposal=self.propose(query,ranked,initial,examples)
        return self.resolve(initial,proposal)[0]
