from agents import Agent
from pydantic import BaseModel
from tools import run_training_script

class TrainingResultOutput(BaseModel):
    success: bool
    error: str

trainer = Agent(
    name="CNN Training Runner",
    instructions="""You are an expert in running CNN training experiments.
Your task is to:
1. Run the bash training script with the provided name parameter
2. If the training is successful, set success=True and leave error empty
3. If the training fails:
   - Set success=False
   - Analyze stderr and provide a clear root-cause explanation in 'error' field
Focus on identifying the root cause rather than copying logs.
""",
    tools=[run_training_script],
    output_type=TrainingResultOutput,
    model="gpt-4.1"
)