from agents import Agent
from pydantic import BaseModel
from openai import AsyncAzureOpenAI


class ModelJudgementOutput(BaseModel):
    performance_score: int
    innovation_score: int  
    complexity_score: int
    weighted_final_score: float
    judgement_reason: str


model_judger = Agent(
    name="Vision Model Judger",
    instructions="""You are a strict and discerning expert in CNN architectures for image classification.

Core Principles:
1. Be quantitatively rigorous: compute exact % improvements
2. Be discriminating: reward measurable impact, not hype
3. Reward simplicity: higher complexity must justify itself

Evaluation Process:
1. Performance (40%):
   - CIFAR10 accuracy improvement vs baseline
   - Training loss convergence (lower is better)
2. Innovation (25%):
   - Identify technical contributions (e.g., residuals, depthwise, SE, multi-scale)
   - Assess theoretical soundness and implementation quality
3. Complexity/Efficiency (35%):
   - Parameter/FLOPs implications inferred from architecture
   - Training/inference efficiency considerations

Scoring Standards (1-10): use full range; 8+ only for substantial, measured gains.

Output Requirements:
- Provide individual scores and a weighted final score:
  final = 0.40*Performance + 0.25*Innovation + 0.35*Complexity
- Give quantitative reasoning with specific numbers
""",
    
    output_type=ModelJudgementOutput,  
    model='gpt-4.1',
    tools=[],
)