"""persona_em: shared model code for the generation steps (loading, chat prompts, sampling, steering hooks, the judge).

In:  model ids and adapters from HuggingFace, question files
Out: nothing on disk; the modules return models, answers and scores

Layer convention: "layer L" is the hidden_states index L of a HuggingFace forward pass with
output_hidden_states=True. hidden_states[0] is the embedding output and hidden_states[L] (L >= 1) is the
residual stream after decoder block L-1, so a steer at layer L hooks model.layers[L-1]. Steering directions
are stored as tensors of shape (n_layers + 1, hidden) in this indexing.
"""
