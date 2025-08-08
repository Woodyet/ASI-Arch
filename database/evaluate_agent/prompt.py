def model_judger_input(element) -> str:
    return f"""# Model Judgement Task (Vision)

## Baseline Reference

### Baseline CNN (Score: 5/10)
- Simple ConvNet with ~1-2M params
- Training Loss: decreasing trend expected
- Test Accuracy (CIFAR-10): ~0.70-0.80 depending on training budget

## New Model Architecture to Evaluate

### Model Name: {element.name}

### Architecture Details:
'''python
{element.program}
'''

### Motivation:
{element.motivation}

### Training Performance (loss.csv row):
{element.result['train']}

### Evaluation Results (benchmark.csv row):
{element.result['test']}

## Evaluation Criteria and Scoring Framework

1. Performance (40%)
- CIFAR10 accuracy improvement vs baseline/parent
- Training loss: convergence speed and stability

2. Architectural Innovation (25%)
- Meaningful changes (e.g., residuals, depthwise separable, SE/CBAM, multi-scale)
- Theoretical soundness, code clarity

3. Complexity and Efficiency (35%)
- Parameter count/FLOPs implications
- Training/inference efficiency

## Scoring Instructions
- Compute exact percentage improvements where applicable
- Weighted score: (Performance × 0.40) + (Innovation × 0.25) + (Complexity × 0.35)
- Be strict: reserve 8+ for substantial, measured gains

Provide concise quantitative reasoning for your score.
"""
