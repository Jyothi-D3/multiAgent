"""
Verify the graph compiles and produces the correct node structure.
Does NOT require an OpenAI key.
"""
from agent.graph import build_graph

graph = build_graph()

# Check nodes exist
nodes = list(graph.nodes)
print("Nodes in graph:", nodes)

expected = {"initialise", "parse_node", "score_node", "availability_node",
            "decide_node", "shortlist_node", "schedule_node", "abort"}
for n in expected:
    assert n in nodes, f"Missing node: {n}"

print("Graph compiles OK — all expected nodes present.")
print("\nGraph compiled successfully - edge inspection skipped (CompiledStateGraph).")
