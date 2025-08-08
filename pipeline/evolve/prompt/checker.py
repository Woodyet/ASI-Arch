def CodeChecker_input(motivation: str) -> str:
    return f"""Check the implemented CNN code for critical issues and fix them if found.

## Motivation (for context)
{motivation}

## YOUR CHECKING TASK

Perform these checks IN ORDER:

### 1. READ AND UNDERSTAND (MANDATORY)
Use read_code_file to examine the implementation. Understand what the code is trying to achieve based on the motivation.

### 2. STRICT CHECKS - MUST FIX IF FOUND

**A. Shape/Channel Consistency** 🔴
- Conv2d out_channels must match BatchNorm2d num_features
- Linear in_features must match channels after AdaptiveAvgPool2d(1) + Flatten
- Ensure classifier receives tensor of shape [N, C]

**B. Forward Path Validity** 🔴
- Return logits of shape [N, num_classes]
- No broken paths or unused tensors that indicate logic errors

**C. Device/Dtype Safety** 🔴
- No hardcoded .cuda(); respect input device
- Avoid creating new CPU tensors when inputs are on GPU

### 3. FLEXIBLE CHECKS - PRESERVE INNOVATION

**D. Logic Validation** 🟢
- Is the approach plausible? Residual wiring correct? Attention modules (SE/CBAM) placed sensibly?
- Maintain gradient flow and avoid unnecessary complexity

### 4. DECISION AND ACTION

IF any issues found in STRICT checks:
1. Use write_code_file to save the FIXED version
2. Preserve the original innovation while fixing issues
3. Set success=False and explain the fix in error field

IF no issues or only minor concerns:
1. Set success=True
2. Leave error empty or note minor concerns

Remember: The goal is to ensure the CNN trains end-to-end with correct shapes and interfaces while preserving the innovative ideas."""