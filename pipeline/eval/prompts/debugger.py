def Debugger_input(motivation: str, previous_error: str) -> str:
    return f"""# Debug Training Error (Vision CNN)

## Design Motivation (Must Preserve)
{motivation}

## Training/Error Log (Last Few Hundred Lines)
{previous_error}

## Task
Analyze the error log, read the CNN architecture code, identify the issue, and fix it with minimal changes. The error originates from the architecture code - the training script is correct.

## Error Analysis Guidelines:
- **Filter framework noise**: Ignore dataloader paths and irrelevant stack traces
- **Extract core error**: Find the actual error message that indicates the problem
- **Identify error type**: Timeout/performance bottleneck, runtime crash, or other failure
- **Focus on architecture**: The root cause is in the target code file, not the training framework

## Key Constraints:
- **Keep main class name \"VisionCNN\"**
- **Preserve model interface**: `build_model(num_classes: int)` must work
- **Avoid changing training hyperparameters here**
- **Preserve design intent** - maintain the core motivation
- **Make minimal changes** - only fix what's necessary

## Fix Strategy Based on Error Type:

### For Timeout/Performance Issues:
- Optimize conv channel widths and strides sensibly
- Ensure use of `nn.AdaptiveAvgPool2d(1)` avoids large fully-connected layers
- Remove redundant ops in forward
- Favor in-place activations and fused ops

### For Runtime Crashes:
- Fix shape/channel mismatches between blocks
- Ensure `BatchNorm2d` channels match conv outputs
- Handle device and dtype issues
- Guard against empty batches

### For Numerical Issues:
- Check for NaNs from invalid operations
- Ensure loss receives logits with correct shape [N, C]

## Process:
1. **Extract key error** from the log
2. **Use read_code_file** to examine `VisionCNN` implementation
3. **Identify specific problem** and minimal fix
4. **Use write_code_file** to apply the fix
5. **Report what was changed** and why

## Critical Reminders:
- **Framework is correct** - focus on architecture code
- **Preserve class names and interfaces**
- **Keep the code CUDA-safe** when tensors are on GPU

Focus on the root cause in the architecture code and make the minimal fix needed to resolve training failures."""
