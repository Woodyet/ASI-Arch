def Analyzer_input(name: str, result: str, motivation: str, ref_context: str) -> str:
    """
    Creates a comprehensive prompt for CNN experiment analysis focusing on accuracy/efficiency trade-offs.
    """
    return f"""# Analysis Request: Model {name} (Vision CNN)

## Resources:
- Results: `{result}`
- Code implementation: Use read_code_file tool to examine the architecture
- Design motivation: {motivation}

## Related Experiments for Comparison:
{ref_context}

## Analysis Requirements:

Please read the results, examine the code implementation, and analyze the design motivation. Your analysis must include:

1. MOTIVATION AND DESIGN EVALUATION
   - Assess the theoretical soundness of the proposed architectural changes
   - Evaluate whether the code implementation reflects the design intention
   - Identify gaps between motivation and implementation

2. RESULTS ANALYSIS
   - Training loss: convergence and stability across logged steps
   - CIFAR-10 accuracy: compare to baseline/parents
   - Identify which blocks likely contributed to changes (e.g., residuals, SE, DWConv)

3. EXPECTATION VS REALITY
   - Do results align with the motivation?
   - Any unexpected degradations/improvements?

4. THEORY WITH EVIDENCE
   - Mechanistic explanation supported by specific code elements
   - Reasoning linking architecture to accuracy/efficiency differences

5. SYNTHESIS AND INSIGHTS
   - Key lessons and trade-offs
   - Actionable suggestions for next iterations

Standards:
- Support claims with evidence from code and results
- Be honest about failures and unexpected outcomes
- Focus on why results occurred, not just what happened
- Keep it concise and high-signal
"""