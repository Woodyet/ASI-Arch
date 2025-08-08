def Summary_input(motivation: str, analysis: str, cognition: str) -> str:
    return f"""# Experience Synthesis Task (Vision CNN)

## Experimental Context

### Design Motivation
{motivation}

### Performance Analysis
{analysis}

### Available Research Cognition
{cognition}

## Synthesis Instructions

Synthesize results into a concise experience summary to guide the Planner agent for CNN architecture iteration.

Include:
- Performance patterns (loss convergence, CIFAR accuracy) and likely causes in code
- Architectural bottlenecks and their evidence
- Research integration opportunities (e.g., residuals, depthwise, SE/CBAM, multi-scale)
- Specific, actionable next steps

Keep it high-signal and directly useful for next design changes.
"""