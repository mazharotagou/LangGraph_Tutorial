from typing import TypedDict, Annotated
from langgraph.graph import StateGraph, END
from operator import add
from langgraph.graph.message import add_messages
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from pydantic import BaseModel
from dotenv import load_dotenv
import os
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langgraph.prebuilt import ToolNode
from langgraph.checkpoint.memory import MemorySaver



load_dotenv(override = True)
os.environ["OPENAI_API_KEY"] = os.getenv("OPENAI_API_KEY")


class ClinGenState(TypedDict):
    patient_id : str
    sequence : str
    qc_passed : bool
    log : Annotated[list, add]
    messages : Annotated[list, add_messages]
    gc_content : float
    codon_counts : dict
    mutations : list
    interpretation : str
    approved : bool
    rejection_note : str
    report :str


#tool
@tool
def lookup_gc_significance(gc_percent : float) -> str:
    """
    Look up the clinical significance of a GC content percentage.
    Use this to interpret whether the GC content is normal, high, or low
    for a coding region.
    """

    if gc_percent > 65:
        return (
            f"GC content of {gc_percent:.1f}% is HIGH. "
            "This may indicate a CpG island, promoter region, or GC-rich repeat. "
            "Consider checking for methylation patterns."
        )
    elif gc_percent < 35:
        return (
            f"GC content of {gc_percent:.1f}% is LOW. "
            "AT-rich regions are common in TATA boxes and some introns. "
            "May affect melting temperature of primers."
        )
    else:
        return (
            f"GC content of {gc_percent:.1f}% is within the normal range (35-65%). "
            "Typical of standard coding exons."
        )

@tool
def check_codon_bias(codon_counts: dict) -> str:
    """
    Analyse codon usage bias from a dictionary of codon counts.
    Use this to flag unusual codon usage that might affect translation efficiency.
    """
    if not codon_counts:
        return "No codon data available."

    total  = sum(codon_counts.values())
    top    = max(codon_counts, key=codon_counts.get)
    ratio  = codon_counts[top] / total

    if ratio > 0.5:
        return (
            f"Strong codon bias detected. Codon '{top}' accounts for "
            f"{ratio*100:.0f}% of all codons. "
            "This may reduce translation efficiency in heterologous expression systems."
        )
    else:
        return (
            f"Codon usage appears balanced. Most frequent codon: '{top}' "
            f"({codon_counts[top]}/{total} occurrences). "
            "No significant bias detected."
        )


@tool
def assess_mutation_risk(mutation_list: list) -> str:
    """
    Assess the clinical risk level based on a list of flagged mutation regions.
    Use this to classify the overall risk as LOW, MODERATE, or HIGH.
    """
    count = len(mutation_list)

    if count == 0:
        return "No flagged regions. Mutation risk: LOW."
    elif count <= 2:
        return (
            f"{count} region(s) flagged: {mutation_list}. "
            "Mutation risk: MODERATE. Recommend Sanger confirmation."
        )
    else:
        return (
            f"{count} regions flagged: {mutation_list}. "
            "Mutation risk: HIGH. Recommend full resequencing."
        )

#Nodes

llm = ChatOpenAI(model = "gpt-4o-mini")
tools = [lookup_gc_significance, check_codon_bias, assess_mutation_risk]
tool_node = ToolNode(tools)
llm_with_tools = llm.bind_tools(tools)
def agent_node(state: ClinGenState) -> dict:
    # Build a prompt that gives the LLM the analysis results
    system = SystemMessage(content=(
        "You are a clinical genomics assistant. "
        "You have access to tools to interpret genomic analysis results. "
        "Use the tools to analyse the findings, then write a clear clinical interpretation."
    ))

    # Package the analysis results as a human message
    analysis_summary = HumanMessage(content=(
        f"Please interpret these genomic analysis results for patient {state['patient_id']}:\n"
        f"- GC Content: {state['gc_content']:.1f}%\n"
        f"- Codon counts: {state['codon_counts']}\n"
        f"- Flagged mutation regions: {state['mutations']}\n\n"
        "Use your tools to look up the significance of each finding, "
        "then provide a clinical interpretation."
    ))

    # Call the LLM — it may respond with tool calls
    response = llm_with_tools.invoke([system] + state["messages"] + [analysis_summary])

    print(f"[Agent] Response type: {'tool_call' if response.tool_calls else 'final_answer'}")
    inter_update = response.content

    return {"messages": [analysis_summary, response], "interpretation" : inter_update}

def should_continue(state: ClinGenState) -> str:
    last_message = state["messages"][-1]

    # If the last message has tool calls — go run the tools
    if last_message.tool_calls:
        return "run_tools"

    # Otherwise — we are done
    return "done"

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


def prepare_review(state : ClinGenState) -> dict:
    review_text = (
        f"\n{'='*60}\n"
        f"CLINICIAN REVIEW REQUIRED\n"
        f"{'='*60}\n"
        f"Patient ID   : {state['patient_id']}\n"
        f"Sequence     : {state['sequence']}\n"
        f"GC Content   : {state['gc_content']:.1f}%\n"
        f"Codon counts : {state['codon_counts']}\n"
        f"Mutations    : {state['mutations']}\n"
        f"\nAI Interpretation:\n{state['interpretation']}\n"
        f"{'='*60}\n"
        f"Please approve or reject this interpretation.\n"
    )
    print (review_text)
    return {
        "log":      ["Review prepared — awaiting clinician approval"],
        "messages": [AIMessage(content="Awaiting clinician review")]
    }

def generate_report(state : ClinGenState) -> dict:
    if not state["approved"]:
        entry = f"Report generation SKIPPED — rejected by clinician. Note: {state['rejection_note']}"
        print(entry)
        return {"report": "REJECTED", "log": [entry]}

    report_lines = [
        "=" * 60,
        "CLINICAL GENOMICS REPORT",
        "=" * 60,
        f"Patient ID    : {state['patient_id']}",
        f"Sequence      : {state['sequence']}",
        f"GC Content    : {state['gc_content']:.1f}%",
        f"Codon Summary : {len(state['codon_counts'])} unique codons",
        f"Mutation Flags: {len(state['mutations'])} regions",
        "",
        "AI INTERPRETATION:",
        state["interpretation"],
        "",
        "STATUS: APPROVED BY CLINICIAN",
        "=" * 60,
    ]
    report = "\n".join(report_lines)
    print(report)
    return {"report": report, "log": ["Report generated and approved"]}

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
graph.add_node("agent",     agent_node)
graph.add_node("tools",     tool_node)
graph.add_node("prepare_review",  prepare_review)
graph.add_node("generate_report", generate_report)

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

graph.add_edge("collect_results", "agent")
graph.add_conditional_edges(
    "agent",
    should_continue,
    {"run_tools" : "tools",
    "done" : "prepare_review"})
graph.add_edge("tools", "agent")
graph.add_edge("prepare_review", "generate_report")
graph.add_edge("generate_report", END)
graph.add_edge("reject_sample", END)

memory = MemorySaver()

app = graph.compile(
    checkpointer = memory,
    interrupt_before = ["generate_report"]
)

initial_state = {
    "patient_id" : "P001",
    "sequence" : "ATCGGCTATCGA",
    "log" : [],
    "qc_passed" : False,
    "messages" : [],
    "gc_content" : 0.0,
    "codon_counts" : {},
    "mutations" : [],
    "interpretation" : "",
    "approved" : False,
    "rejection_note" : "",
    "report" : ""

}


config = {"configurable":{"thread_id":"patient-p001-run-001"}}
response = app.invoke(initial_state, config = config)

print("\n=== PIPELINE PAUSED — Awaiting clinician input ===")


saved = app.get_state(config)
print("Current node:", saved.next)
print("Interpretation:", saved.values["interpretation"][:100], "...")


print("\n=== PHASE 2: Clinician approved — resuming pipeline ===\n")

final_result = app.invoke(
    {"approved": True, "rejection_note": ""},   # clinician's decision
    config=config                                 # same thread_id!
)

print("\n--- Final Report ---")
print(final_result["report"])


"""
test_state = {
    "patient_id" : "P001",
    "sequence" : "ATCGGCTATCGA",
    "log" : []
}

result = receive_sample(test_state)
print(result)
"""