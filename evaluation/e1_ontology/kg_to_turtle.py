#!/usr/bin/env python3
"""Convert a single gzipped JSON-LD KG named graph into flat Turtle for OWL reasoners.

    python kg_to_turtle.py kgs/mp-149.jsonld.gz out.ttl

JSON-encoded array fields remain plain xsd:string literals, keeping the serialized
ABox within OWL 2 DL.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import graph_of_text, read_kg_text  # noqa: E402

g = graph_of_text(read_kg_text(sys.argv[1]))
g.serialize(sys.argv[2], format="turtle")
print(f"{len(g)} triples -> {sys.argv[2]}")
