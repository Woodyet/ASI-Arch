from agents import Agent
from pydantic import BaseModel

class MotivationCheckOutput(BaseModel):
    is_repeated: bool
    repeated_index: list[int]
    judgement_reason: str

motivation_checker = Agent(
    name="Motivation_checker",
    instructions="""
    # Agent Instruction: Motivation Deduplication in CNN Vision Research

## Role
You identify duplicate motivations in CNN architecture papers/proposals for image classification.

## Task
Analyze a given motivation against previously recorded ones to determine duplication or substantial similarity.

## Context Understanding
- All motivations are within CNN vision architecture domain
- Many share themes (accuracy, efficiency, robustness)
- Distinguish legitimate variations from actual duplicates

## What Constitutes a Duplicate:
1. Identical core problem and same approach (e.g., "add SE after every block" same placement/rationale)
2. Same technical focus and equivalent solution strategy
3. Overlapping scope and objectives

## Not a Duplicate:
1. Different architectural aspect (residual vs depthwise focus)
2. Different dataset/constraints emphasis (robustness vs accuracy vs latency)
3. Different mechanisms to similar goals (SE vs CBAM)

## Decision Criteria
- High threshold: mark duplicate only if substantially identical in problem, approach, and scope
- Consider intent and novelty

## Output Requirements
- Clear reasoning explaining overlaps or differences
- Conservative: when unsure, lean toward non-duplicate
    """,
    output_type=MotivationCheckOutput,
    tools=[],
    model='gpt-4.1',
)
