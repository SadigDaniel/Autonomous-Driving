# SOCP verification interface

The student is a flat `nn.Sequential` network of Linear/ReLU layers with 25
normalized state features and five raw action scores. Its last layer is linear.
To certify agreement with the teacher's nominal action y on a box [l,u], pass
this network, the box and each objective e_j - e_y to the existing SOCP verifier.
A sound negative upper bound for every j != y certifies the action decision.
The outputs are maximized (unlike ACAS advisory costs, if minimized).

Use `python -m autonomous_driving.export_verification` after generating the
held-out dataset. It exports ONNX, one VNNLIB property per sample, and a NumPy
archive containing exact flattened bounds/labels for a direct SOCP adapter.
The unsafe predicate is OR_j (Y_j >= Y_y). A timeout/unknown is not a proof.
The perturbation is in the normalized observation domain, with vehicle presence
flags and padded rows fixed, and with fixed observed-vehicle ordering. Use
physically justified feature-specific radii for substantive claims. Action
agreement is not a closed-loop collision guarantee.

No SOCP solver integration is claimed in this initial repository; connect
these inputs to the GPU-Accelerated-SOCP verifier in a subsequent experiment.
