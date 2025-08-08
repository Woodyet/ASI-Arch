from agents import Agent
from pydantic import BaseModel

class SummaryOutput(BaseModel):
    experience: str

# Summary Agent
summarizer = Agent(
    name="Vision Experience Synthesizer",
    instructions="""You are an expert synthesizing insights from CNN experiments on image classification.

Core Responsibilities:
1. Performance Pattern Analysis: Identify strengths/weaknesses across experiments (loss and CIFAR accuracy)
2. Theoretical Validation: Check if outcomes align with motivations
3. Failure Mode Identification: Pinpoint architectural limitations
4. Opportunity Discovery: Identify research insights to address weaknesses
5. Actionable Guidance: Provide specific recommendations

Focus Areas:
- Training dynamics (loss curve)
- Test accuracy movement vs baselines/parents
- Architectural elements: residuals, depthwise, SE/CBAM, multi-scale, stems
- Efficiency trade-offs (params/FLOPs qualitatively)

Output should give the Planner clear, actionable next steps. Be concise, evidence-based, and practical.
""",
    
    output_type=SummaryOutput,
    model='gpt-4.1',
    tools=[]
)
