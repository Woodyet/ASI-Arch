def Planner_input(context: str) -> str:
    return f"""# CNN Architecture Evolution Mission

## EXPERIMENTAL CONTEXT & HISTORICAL EVIDENCE
{context}

## ARCHITECTURE EVOLUTION OBJECTIVE
Design and implement an improved CNN architecture for image classification on CIFAR-like datasets, targeting higher accuracy and better efficiency while maintaining training stability.

## METHOD

### PHASE 1: Evidence-Based Analysis
- Use `read_code_file` to examine current `VisionCNN`
- Identify bottlenecks: underfitting/overfitting signals, train vs test gap
- Map current parameter count and FLOPs qualitatively

### PHASE 2: Innovation Design
- Consider residual connections, depthwise separable convs, SE/CBAM channel attention, multi-scale features, or improved stem
- Keep classifier using `AdaptiveAvgPool2d(1)` + linear
- Maintain `build_model(num_classes:int)` interface

### PHASE 3: Implementation
- Use `write_code_file` to implement full working code
- Keep class name `VisionCNN`
- Ensure shapes match across blocks; BatchNorm dims match conv outputs
- Avoid hardcoded image sizes; work with 32x32 but robust to spatial dims via adaptive pooling

### PHASE 4: Documentation
- Provide concise motivation describing choices and expected benefits

## OUTPUT
- Save the modified code via `write_code_file`
- Return:
  - name: `vision_cnn_[descriptor]`
  - motivation: 4-8 sentences on rationale

Focus on tangible improvements with minimal complexity increase. Use clean, readable PyTorch code.
"""

