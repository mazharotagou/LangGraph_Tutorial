from typing import TypedDict, Annotated
from langgraph.graph import StateGraph, END
from operator import add
from langgraph.graph.message import add_messages
from langchain_core.messages import AIMessage
from pydantic import BaseModel

class ClinGenState(TypedDict):
    patient_id : str
    sequence : str
    qc_passed : bool
    log : Annotated[list, add]
    messages : Annotated[list, add_messages]
    gc_content : float
    codon_counts : dict
    mutations : list

#Nodes

def receive_sample(state : ClinGenState) -> dict:
    patient = state["patient_id"]
    seq = state["sequence"]
    log = state["log"]

    entry = f"Sample received for patient {patient}. Sequence length: {len(seq)} bp"
    print (entry)

    return {
        "log" : [entry],
        "messages" : [AIMessage(content = entry)]
    }

def validate_sequence(state:ClinGenState) -> dict:
    seq = state["sequence"].upper()
    valid_bases = set("ATCGN")
    invalid = [b for b in seq if b not in valid_bases]
    QC_passed = len(invalid) == 0

    entry = f"QC {'PASSED' if QC_passed else 'FAILED'} - {len(seq)} bases checked"
    
    print (entry)
    return {
        "log" : [entry],
        "qc_passed" : QC_passed,
        "messages" : [AIMessage(content = entry)]
    }

#decision function
def qc_gate(state : ClinGenState) -> str:
    if state["qc_passed"]:
        return "proceed"
    else:
        return "reject"

#downstream nodes

def start_analysis(state : ClinGenState) -> dict:
    entry = f"QC passed. Starting analysis for patient {state['patient_id']}..."
    print (entry)
    return {
        "log":[entry]
    }

def reject_sample(state : ClinGenState) -> dict:
    entry = f"Sample REJECTED for patient {state['patient_id']}. Reason: QC Failure"
    print (entry)
    return {
        "log" : [entry]
    }

def calc_gc(state: ClinGenState) -> dict:
    seq = state["sequence"].upper()
    gc  = (seq.count("G") + seq.count("C")) / len(seq) * 100
    entry = f"GC Content: {gc:.1f}%"
    print(entry)
    return {"gc_content": gc, "log": [entry]}


# ── Analysis Node 2: Codon Frequency ─────────────────────────────────
def calc_codons(state: ClinGenState) -> dict:
    seq    = state["sequence"].upper()
    codons = [seq[i:i+3] for i in range(0, len(seq)-2, 3)]
    counts = {}
    for codon in codons:
        counts[codon] = counts.get(codon, 0) + 1
    entry = f"Codons found: {len(counts)} unique codons from {len(codons)} total"
    print(entry)
    return {"codon_counts": counts, "log": [entry]}


# ── Analysis Node 3: Simple Mutation Scan ────────────────────────────
def scan_mutations(state: ClinGenState) -> dict:
    seq = state["sequence"].upper()
    # Simplified: flag any run of 4+ identical bases as a potential repeat
    mutations = []
    i = 0
    while i < len(seq):
        j = i
        while j < len(seq) and seq[j] == seq[i]:
            j += 1
        if j - i >= 4:
            mutations.append(f"Homopolymer run at pos {i}: {seq[i]}×{j-i}")
        i = j
    entry = f"Mutation scan: {len(mutations)} flagged regions"
    print(entry)
    return {"mutations": mutations, "log": [entry]}


def collect_results(state : ClinGenState) -> dict:
    summary = (
        f"Analysis complete for {state['patient_id']}:\n"
        f"  GC Content  : {state['gc_content']:.1f}%\n"
        f"  Unique codons: {len(state['codon_counts'])}\n"
        f"  Flagged regions: {len(state['mutations'])}"
    )

    print (summary)
    return {
        "log" : [summary],
        "messages" : [AIMessage(content=summary)]
    }

#State Graph building




graph = StateGraph(ClinGenState)

graph.add_node(receive_sample, "receive_sample")
graph.add_node(validate_sequence, "validate_sequence")
graph.add_node(start_analysis, "start_analysis")
graph.add_node(reject_sample, "reject_sample")
graph.add_node(calc_gc, "calc_gc")
graph.add_node(calc_codons, "calc_codons")
graph.add_node(scan_mutations,"scan_mutations")
graph.add_node(collect_results, "collect_results")

graph.set_entry_point("receive_sample")

graph.add_edge("receive_sample", "validate_sequence")
graph.add_conditional_edges(
    "validate_sequence",
    qc_gate,{
        "proceed" : "start_analysis",
        "reject" : "reject_sample"

    }
)
graph.add_edge("start_analysis", "calc_gc")
graph.add_edge("start_analysis", "calc_codons")
graph.add_edge("start_analysis", "scan_mutations")

graph.add_edge("calc_gc", "collect_results")
graph.add_edge("calc_codons", "collect_results")
graph.add_edge("scan_mutations", "collect_results")

graph.add_edge("collect_results", END)
graph.add_edge("reject_sample", END)

app = graph.compile()

initial_state = {
    "patient_id" : "P001",
    "sequence" : "ATCGGCTATCGA",
    "log" : [],
    "qc_passed" : False,
    "messages" : [],
    "gc_content" : 0.0,
    "codon_counts" : {},
    "mutations" : []
}

response = app.invoke(initial_state)

print("\n --- Final State ---")
print (response)
print(app.get_graph().draw_ascii())


"""
test_state = {
    "patient_id" : "P001",
    "sequence" : "ATCGGCTATCGA",
    "log" : []
}

result = receive_sample(test_state)
print(result)
"""