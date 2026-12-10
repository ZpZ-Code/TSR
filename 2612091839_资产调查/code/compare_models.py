"""Layer-wise cosine similarity between two different models' read-outs on the same items (same tokenizer / prompt).
python compare_models.py qwen.pt timeomni.pt"""
import sys, torch
A, B = torch.load(sys.argv[1]), torch.load(sys.argv[2])
for k in ("last", "ser", "ans"):
    cs = torch.stack([torch.nn.functional.cosine_similarity(A[i][k].float(), B[i][k].float(), dim=-1) for i in A if i in B])  # [n,33]
    m = cs.mean(0)
    print(f"{k:4s} layers 0,4,8,12,16,20,24,28,31,32:", " ".join(f"{m[j]:.3f}" for j in [0, 4, 8, 12, 16, 20, 24, 28, 31, 32]))
