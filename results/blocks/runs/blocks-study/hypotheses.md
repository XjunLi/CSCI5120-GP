# Blocks search · development split

Each curve follows the best eligible model after each round. Lower BPB is better.

## Seed 42 · fixed

Baseline 1.468116 BPB

1. From round 0 · {"window_pattern": "SSSSLL"} · lower_bpb · 1.473675 BPB · rejected
   window_pattern SSSSLL should work because it increases the context window complexity, potentially allowing the model to capture more intricate patterns in the data, which may lead to better compression efficiency and lower BPB.

2. From round 0 · {"window_pattern": "SL"} · lower_bpb · 1.469617 BPB · rejected
   window_pattern SL should work because it reduces the complexity of the context window compared to SSSSLL, which may lead to more efficient processing and lower BPB by simplifying the attention mechanism&#x27;s computational load.

3. From round 0 · {"mlp": "swiglu"} · lower_bpb · 1.479976 BPB · rejected
   mlp swiglu should work because it is a more efficient and scalable activation function compared to relu2, which may lead to better gradient flow and lower BPB by improving the model&#x27;s ability to capture complex patterns with fewer parameters.

4. From round 0 · {"kv_heads": 4} · lower_bpb · 1.479439 BPB · rejected
   kv_heads 4 should work because increasing the number of key-value heads can enhance the model&#x27;s ability to capture diverse patterns in the data, potentially leading to lower BPB by improving the attention mechanism&#x27;s efficiency and representation.

5. From round 0 · {"window_pattern": "L"} · lower_bpb · 1.468968 BPB · rejected
   window_pattern L should work because it simplifies the context window structure significantly, which may reduce computational overhead and improve efficiency, leading to lower BPB by making the attention mechanism more straightforward and effective.

6. From round 0 · {"mlp": "gelu"} · lower_bpb · 1.485929 BPB · rejected
   mlp gelu should work because it is a widely used activation function that provides smooth gradients and better numerical stability compared to relu2, which may lead to lower BPB by improving the model&#x27;s training efficiency and generalization.

## Seed 42 · adaptive

Baseline 1.468116 BPB

1. From round 0 · {"window_pattern": "SSSSLL"} · lower_bpb · 1.473917 BPB · rejected
   window_pattern SSSSLL should work because it increases the context window complexity, potentially allowing the model to capture more intricate patterns in the data, which may lead to better compression efficiency and lower BPB.

2. From round 0 · {"window_pattern": "SL"} · lower_bpb · 1.471174 BPB · rejected
   window_pattern SL should work because it reduces the complexity of the context window compared to SSSSLL, which may lead to more efficient processing and lower BPB by simplifying the attention mechanism&#x27;s computational load.

3. From round 0 · {"mlp": "swiglu"} · lower_bpb · 1.488313 BPB · rejected
   mlp swiglu should work because it is a more efficient and scalable activation function compared to relu2, which may lead to better gradient flow and lower BPB by improving the model&#x27;s ability to capture complex patterns with fewer parameters.

4. From round 0 · {"kv_heads": 4} · lower_bpb · 1.480237 BPB · rejected
   kv_heads 4 should work because increasing the number of key-value heads can enhance the model&#x27;s ability to capture diverse patterns in the data, potentially leading to better compression efficiency and lower BPB by improving the attention mechanism.

5. From round 0 · {"window_pattern": "L"} · lower_bpb · 1.466133 BPB · kept
   window_pattern L should work because it simplifies the context window structure, potentially reducing the computational overhead of the attention mechanism and leading to lower BPB by making the model more efficient in processing information.

6. From round 5 · {"value_gate": "constant"} · lower_bpb · 1.476985 BPB · rejected
   value_gate constant should work because it simplifies the value gate mechanism, potentially reducing computational overhead and improving efficiency, which may lead to lower BPB by making the model&#x27;s attention more consistent and less resource-heavy.

## Seed 43 · fixed

Baseline 1.477098 BPB

1. From round 0 · {"window_pattern": "SSSSLL"} · lower_bpb · 1.484412 BPB · rejected
   window_pattern SSSSLL should work because it may allow for more efficient attention patterns compared to the current SSSL, potentially improving the model&#x27;s ability to capture long-range dependencies and reduce redundancy in the attention mechanism.

2. From round 0 · {"window_pattern": "SL"} · lower_bpb · 1.479459 BPB · rejected
   window_pattern SL should work because it may reduce the computational overhead compared to more complex patterns like SSSL, allowing for more efficient memory usage and potentially improving the model&#x27;s training efficiency without sacrificing performance.

3. From round 0 · {"mlp": "swiglu"} · lower_bpb · 1.478139 BPB · rejected
   mlp swiglu should work because it may provide better gradient flow and efficiency compared to relu2, potentially leading to improved training dynamics and lower bits per byte (BPB) without sacrificing model performance.

4. From round 0 · {"kv_heads": 4} · lower_bpb · 1.489383 BPB · rejected
   kv_heads 4 should work because increasing the number of key-value heads may enhance the model&#x27;s ability to capture diverse patterns in the data, potentially leading to better compression efficiency and lower bits per byte (BPB) without compromising

5. From round 0 · {"window_pattern": "L"} · lower_bpb · 1.483374 BPB · rejected
   window_pattern L should work because it may simplify the attention mechanism by reducing the complexity of the pattern compared to more intricate ones like SSSL, potentially improving computational efficiency and allowing for better compression without de

6. From round 0 · {"mlp": "gelu"} · lower_bpb · 1.485244 BPB · rejected
   mlp gelu should work because it may provide better activation properties compared to relu2, potentially leading to improved training dynamics and lower bits per byte (BPB) without sacrificing model performance.

## Seed 43 · adaptive

Baseline 1.477098 BPB

1. From round 0 · {"window_pattern": "SSSSLL"} · lower_bpb · 1.486903 BPB · rejected
   window_pattern SSSSLL should work because it increases the context window complexity, potentially allowing the model to capture more intricate patterns in the data, which may lead to better compression efficiency and lower BPB.

2. From round 0 · {"window_pattern": "SL"} · lower_bpb · 1.478785 BPB · rejected
   window_pattern SL should work because it reduces the complexity of the context window compared to SSSSLL, which may lead to more efficient processing and lower BPB by simplifying the attention mechanism&#x27;s computational load.

3. From round 0 · {"mlp": "swiglu"} · lower_bpb · 1.478517 BPB · rejected
   mlp swiglu should work because it is a more efficient activation function compared to relu2, which may lead to better gradient flow and lower BPB by improving the model&#x27;s ability to capture complex patterns with fewer parameters.

4. From round 0 · {"kv_heads": 4} · lower_bpb · 1.486949 BPB · rejected
   kv_heads 4 should work because increasing the number of key-value heads may enhance the model&#x27;s ability to capture diverse patterns in the data, potentially leading to lower BPB by improving the attention mechanism&#x27;s efficiency and representation.

5. From round 0 · {"window_pattern": "L"} · lower_bpb · 1.478968 BPB · rejected
   window_pattern L should work because it simplifies the context window structure, potentially reducing the computational overhead of the attention mechanism and improving efficiency, which may lead to lower BPB by focusing on more relevant information.

6. From round 0 · {"mlp": "gelu"} · lower_bpb · 1.483722 BPB · rejected
   mlp gelu should work because it is a widely used activation function that may provide better gradient flow and stability compared to relu2, which could lead to lower BPB by improving the model&#x27;s training efficiency and representation capability

## Seed 44 · fixed

Baseline 1.478821 BPB

1. From round 0 · {"window_pattern": "SSSSLL"} · lower_bpb · 1.481677 BPB · rejected
   window_pattern SSSSLL should work because it may allow more efficient context utilization by increasing the number of sliding segments, potentially improving the model&#x27;s ability to capture long-range dependencies and reduce redundancy in the attention机制.

2. From round 0 · {"window_pattern": "SL"} · lower_bpb · 1.479466 BPB · rejected
   window_pattern SL should work because it may reduce the computational overhead compared to more complex patterns like SSSSLL, allowing the model to focus on relevant segments more efficiently and potentially improve the bits per byte (BPB) metric.

3. From round 0 · {"window_pattern": "L"} · lower_bpb · 1.483311 BPB · rejected
   window_pattern L should work because it simplifies the attention mechanism by reducing the number of sliding segments, which may lower computational complexity and improve efficiency, potentially leading to a lower BPB metric.

4. From round 0 · {"mlp": "swiglu"} · lower_bpb · 1.494543 BPB · rejected
   mlp swiglu should work because it may provide better efficiency and performance compared to relu2, potentially reducing the bits per byte (BPB) metric by improving the model&#x27;s ability to capture complex patterns with fewer parameters.

5. From round 0 · {"mlp": "gelu"} · lower_bpb · 1.490980 BPB · rejected
   mlp gelu should work because it may offer better activation properties compared to swiglu, potentially leading to more stable training dynamics and improved efficiency, which could result in a lower BPB metric.

6. From round 0 · {"kv_heads": 4} · lower_bpb · 1.484609 BPB · rejected
   kv_heads 4 should work because increasing the number of key-value heads may enhance the model&#x27;s ability to capture diverse patterns in the data, potentially leading to a lower BPB metric by improving the efficiency of attention mechanisms.

## Seed 44 · adaptive

Baseline 1.478821 BPB

1. From round 0 · {"window_pattern": "SSSSLL"} · lower_bpb · 1.482898 BPB · rejected
   window_pattern SSSSLL should work because it may allow more efficient context utilization by increasing the number of sliding segments, potentially improving the model&#x27;s ability to capture long-range dependencies and reduce redundancy in the attention机制.

2. From round 0 · {"window_pattern": "SL"} · lower_bpb · 1.477549 BPB · kept
   window_pattern SL should work because it may reduce the computational overhead compared to more complex patterns like SSSSLL, allowing for more efficient attention computation while maintaining the ability to capture relevant long-range dependencies.

3. From round 2 · {"window_pattern": "L"} · lower_bpb · 1.478383 BPB · rejected
   window_pattern L should work because it may further reduce the computational overhead by simplifying the attention mechanism, allowing for more efficient processing while maintaining the ability to capture relevant dependencies.

4. From round 2 · {"kv_heads": 4} · lower_bpb · 1.478559 BPB · rejected
   kv_heads 4 should work because increasing the number of key-value heads may enhance the model&#x27;s ability to capture diverse patterns in the data, potentially leading to better compression and lower bits per byte (BPB) without sacrificing performance.

5. From round 2 · {"mlp": "swiglu"} · lower_bpb · 1.487560 BPB · rejected
   mlp swiglu should work because it may provide more efficient non-linear transformations compared to relu2, potentially improving the model&#x27;s ability to capture complex patterns and leading to lower bits per byte (BPB) without sacrificing model

6. From round 2 · {"value_gate": "constant"} · lower_bpb · 1.479587 BPB · rejected
   value_gate constant should work because it may reduce the model&#x27;s parameter count and computational overhead compared to learned gates, potentially leading to more efficient training and lower bits per byte (BPB) without sacrificing performance.
